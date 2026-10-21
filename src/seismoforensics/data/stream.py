"""
Disk-bounded streaming waveform pipeline (P2).

Raw miniSEED is the expensive part of this project: a single event-station
record runs ~300 KB, so archiving them for tens of thousands of events costs
tens of gigabytes. The model never reads that data directly -- ``model.yaml``
asks for a 60 s window at 50 sps on one component, which is 3,000 samples, or
6 KB as float16. That is a ~50x reduction.

So this module never keeps raw waveforms. For each event-station pair it:

1. fetches the miniSEED to a scratch cache,
2. preprocesses it (response removal, resample, SNR/clipping QC),
3. extracts the physics discriminants,
4. extracts one fixed-length window centred on the P-arrival,
5. **deletes the raw file**,

and writes only two compact artifacts: a feature table (Parquet, ~300 B/row)
and a window store (float16 ``.npy``, 6 KB/row). A hard cache cap is enforced
between events so a long run cannot fill the disk.

Usage::

    from seismoforensics.data.stream import WaveformStreamer

    streamer = WaveformStreamer(cfg)          # full configs/data.yaml
    result = streamer.run(catalog_df, max_events=300)
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client, RoutingClient
from obspy.clients.fdsn.header import FDSNException, FDSNNoDataException
from obspy.geodetics.base import gps2dist_azimuth

from seismoforensics.data.preprocessing import Preprocessor
from seismoforensics.features.discriminants import DiscriminantExtractor
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

_EARTH_RADIUS_KM = 6371.0088


@dataclass
class StreamResult:
    """Outcome of a streaming run.

    Attributes:
        features_path: Parquet file holding one row per accepted trace.
        windows_path: ``.npy`` file of shape ``[n_traces, n_samples]``, float16.
        n_events_attempted: Events pulled from the catalog.
        n_traces_kept: Traces that passed QC and produced a window.
        n_failed: Event-station attempts that yielded nothing.
        peak_cache_mb: Largest observed scratch-cache size.
    """

    features_path: Path
    windows_path: Path
    n_events_attempted: int = 0
    n_traces_kept: int = 0
    n_failed: int = 0
    peak_cache_mb: float = 0.0
    failures: dict[str, int] = field(default_factory=dict)


class WaveformStreamer:
    """Fetch, preprocess, featurise and discard waveforms under a disk cap.

    Args:
        config: The full ``configs/data.yaml`` mapping (uses the ``waveforms``,
            ``preprocessing`` and ``features`` sections).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        wcfg = config.get("waveforms", {})
        pcfg = config.get("preprocessing", {})
        fcfg = config.get("features", {})
        scfg = config.get("streaming", {})

        self.client_name: str = wcfg.get("client", "EARTHSCOPE")
        self.routing: str | None = wcfg.get("routing")
        self.radius_km: float = scfg.get("station_radius_km", wcfg.get("station_radius_km", 120.0))
        self.channels: list[str] = scfg.get("channels", ["BH?", "HH?"])
        self.max_stations: int = scfg.get("max_stations_per_event", 3)
        self.pre_origin_s: float = wcfg.get("pre_origin_s", -30.0)
        self.post_origin_s: float = wcfg.get("post_origin_s", 300.0)

        self.target_rate: float = pcfg.get("target_sample_rate", 50.0)
        self.window_s: float = scfg.get("window_s", 60.0)
        self.n_samples: int = int(self.window_s * self.target_rate)
        self.pre_p_s: float = scfg.get("pre_p_s", 5.0)

        self.scratch_dir = Path(scfg.get("scratch_dir", "data/interim/_scratch"))
        self.inventory_dir = Path(scfg.get("inventory_dir", "data/interim/_inventory"))
        self.require_response: bool = scfg.get("require_response", True)
        self.out_dir = Path(scfg.get("output_dir", "data/processed"))
        self.cache_cap_mb: float = scfg.get("cache_cap_mb", 512.0)

        self.preprocessor = Preprocessor(pcfg)
        self.extractor = DiscriminantExtractor(fcfg)

    # ------------------------------------------------------------------
    def _make_client(self) -> Any:
        """Build the FDSN client (federated router when configured)."""
        if self.routing:
            return RoutingClient(self.routing)
        return Client(self.client_name)

    def _cache_mb(self) -> float:
        """Current scratch-cache size in MB."""
        if not self.scratch_dir.exists():
            return 0.0
        return sum(p.stat().st_size for p in self.scratch_dir.rglob("*") if p.is_file()) / 1e6

    def _purge_scratch(self) -> None:
        """Delete the scratch cache outright; nothing in it is needed again."""
        if self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir, ignore_errors=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def _estimate_s_arrival(
        self,
        t_origin: UTCDateTime,
        event_lat: float,
        event_lon: float,
        depth_km: float,
        station_lat: float,
        station_lon: float,
    ) -> UTCDateTime | None:
        """Estimate the S-arrival with TauPy, mirroring the P-arrival estimator.

        Without this the P/S amplitude ratio -- the classic earthquake/explosion
        discriminant, and the most physically meaningful feature in the set --
        comes back NaN for every trace.
        """
        from obspy.geodetics import locations2degrees  # noqa: PLC0415

        dist_deg = locations2degrees(event_lat, event_lon, station_lat, station_lon)
        try:
            arrivals = self.preprocessor.taup.get_travel_times(
                source_depth_in_km=max(depth_km, 0.0),
                distance_in_degree=dist_deg,
                phase_list=["S", "Sn", "Sg"],
            )
        except Exception as exc:
            log.warning("taup_s_failed", error=str(exc))
            return None
        if not arrivals:
            return None
        return t_origin + min(arrivals, key=lambda a: a.time).time

    # ------------------------------------------------------------------
    def _extract_window(self, stream: Any, p_arrival: UTCDateTime) -> np.ndarray | None:
        """Cut a fixed-length window starting ``pre_p_s`` before the P-arrival.

        Returns a float32 array of exactly ``n_samples``, zero-padded if the
        trace ends early, or ``None`` if no usable vertical component exists.
        """
        tr = None
        for comp in ("Z", "N", "E"):
            sel = stream.select(component=comp)
            if len(sel):
                tr = sel[0]
                break
        if tr is None:
            return None

        t0 = p_arrival - self.pre_p_s
        cut = tr.copy().trim(t0, t0 + self.window_s, pad=True, fill_value=0.0)
        data = np.asarray(cut.data, dtype=np.float32)
        if data.size < self.n_samples:
            data = np.pad(data, (0, self.n_samples - data.size))
        return data[: self.n_samples]

    # ------------------------------------------------------------------
    def prefilter_by_station_coverage(
        self, catalog: pd.DataFrame, client: Any | None = None
    ) -> pd.DataFrame:
        """Drop events with no station inside the search radius.

        Previously every event cost a station-search round trip, and roughly four
        in five came back empty -- the search itself was the bottleneck, not the
        waveform download. Fetching the regional inventory once and testing
        events against it locally removes that waste entirely, so the streaming
        budget is spent only on events that can actually yield data.

        Args:
            catalog: Events to filter.
            client: FDSN client; built from config when omitted.

        Returns:
            The subset of ``catalog`` with at least one station within
            ``station_radius_km``. Returns the input unchanged if the inventory
            request fails, so a flaky endpoint degrades rather than blocks.
        """
        if catalog.empty:
            return catalog
        client = client or self._make_client()
        pad = self.radius_km / 111.19
        try:
            inv = client.get_stations(
                minlatitude=float(catalog.latitude.min()) - pad,
                maxlatitude=float(catalog.latitude.max()) + pad,
                minlongitude=float(catalog.longitude.min()) - pad,
                maxlongitude=float(catalog.longitude.max()) + pad,
                channel=",".join(self.channels),
                level="station",
            )
        except Exception as exc:
            log.warning("prefilter_inventory_failed", error=str(exc))
            return catalog

        coords = np.array(
            [(sta.latitude, sta.longitude) for net in inv for sta in net], dtype=float
        )
        if coords.size == 0:
            log.warning("prefilter_no_stations")
            return catalog.iloc[0:0]

        ev = np.radians(catalog[["latitude", "longitude"]].to_numpy(dtype=float))
        st = np.radians(coords)
        # Great-circle distance from every event to every station.
        dlat = ev[:, 0:1] - st[None, :, 0]
        dlon = ev[:, 1:2] - st[None, :, 1]
        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(ev[:, 0:1]) * np.cos(st[None, :, 0]) * np.sin(dlon / 2) ** 2
        )
        dist_km = 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        keep = (dist_km <= self.radius_km).any(axis=1)

        log.info(
            "prefilter_complete",
            n_in=len(catalog),
            n_kept=int(keep.sum()),
            n_stations=len(coords),
        )
        return pd.DataFrame(catalog[keep]).reset_index(drop=True)

    # ------------------------------------------------------------------
    def run(
        self,
        catalog: pd.DataFrame,
        max_events: int | None = None,
        progress_every: int = 25,
    ) -> StreamResult:
        """Stream waveforms for catalog events, keeping only compact artifacts.

        Args:
            catalog: Catalog DataFrame (``event_id``, ``origin_time_utc``,
                ``latitude``, ``longitude``, ``depth_km``, ``magnitude``,
                ``class_label``).
            max_events: Stop after this many events (MVP runs).
            progress_every: Log a progress line at this interval.

        Returns:
            A :class:`StreamResult` naming the two artifacts written.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._purge_scratch()
        client = self._make_client()

        events = catalog if max_events is None else catalog.head(max_events)
        rows: list[dict[str, Any]] = []
        windows: list[np.ndarray] = []
        result = StreamResult(
            features_path=self.out_dir / "features.parquet",
            windows_path=self.out_dir / "windows.npy",
        )

        for n, (_, ev) in enumerate(events.iterrows(), 1):
            result.n_events_attempted += 1
            try:
                kept = self._process_event(client, ev, rows, windows)
                result.n_traces_kept += kept
                if kept == 0:
                    result.n_failed += 1
            except Exception as exc:  # one bad event must not kill the run
                result.n_failed += 1
                key = type(exc).__name__
                result.failures[key] = result.failures.get(key, 0) + 1
                log.warning("stream_event_failed", event_id=ev.get("event_id"), error=str(exc))

            # Disk guard: the scratch cache is disposable, so purge on every event.
            result.peak_cache_mb = max(result.peak_cache_mb, self._cache_mb())
            self._purge_scratch()

            if n % progress_every == 0:
                log.info(
                    "stream_progress",
                    events=n,
                    traces=result.n_traces_kept,
                    failed=result.n_failed,
                )

        self._purge_scratch()

        if not rows:
            log.warning("stream_no_traces")
            return result

        feats = pd.DataFrame(rows)
        feats.to_parquet(result.features_path, index=False)
        np.save(result.windows_path, np.asarray(windows, dtype=np.float16))

        size_mb = (result.features_path.stat().st_size + result.windows_path.stat().st_size) / 1e6
        log.info(
            "stream_complete",
            n_traces=len(feats),
            n_events=feats["event_id"].nunique(),
            artifacts_mb=round(size_mb, 1),
            peak_cache_mb=round(result.peak_cache_mb, 1),
        )
        return result

    # ------------------------------------------------------------------
    def _process_event(
        self,
        client: Any,
        ev: pd.Series,
        rows: list[dict[str, Any]],
        windows: list[np.ndarray],
    ) -> int:
        """Stream up to ``max_stations`` traces for one event. Returns count kept."""
        event_id = str(ev["event_id"])
        origin = UTCDateTime(pd.Timestamp(ev["origin_time_utc"]).to_pydatetime())
        lat, lon = float(ev["latitude"]), float(ev["longitude"])
        depth = float(ev.get("depth_km", 0.0) or 0.0)

        # Ask for channels explicitly so we do not chase stations that lack them.
        # level="response" (not "channel") so the instrument response travels
        # with the inventory. Without it every trace stays in raw counts and the
        # amplitude features encode the instrument rather than the source.
        inv = client.get_stations(
            latitude=lat,
            longitude=lon,
            maxradius=self.radius_km / 111.19,
            channel=",".join(self.channels),
            starttime=origin - 60,
            endtime=origin + self.post_origin_s + 60,
            level="response",
        )

        kept = 0
        for net in inv:
            if kept >= self.max_stations:
                break
            for sta in net:
                if kept >= self.max_stations:
                    break
                chans = sorted({c.code for c in sta.channels})
                if not chans:
                    continue
                # Station metadata lists channels across every operating epoch, so
                # the first one is often dead at this particular origin time.
                # Trying each family the station advertises, in configured
                # preference order, recovers most of what a single guess loses --
                # FDSNNoDataException was the largest single source of waste.
                families = [
                    pref[:2] + "?"
                    for pref in self.channels
                    if any(c.startswith(pref[:2]) for c in chans)
                ] or [chans[0][:2] + "?"]
                inv_path = self._station_inventory_path(inv, net.code, sta.code)
                for chan in families:
                    got = self._fetch_and_featurise(
                        client,
                        event_id,
                        ev,
                        net.code,
                        sta,
                        chan,
                        origin,
                        lat,
                        lon,
                        depth,
                        rows,
                        windows,
                        inv_path,
                    )
                    if got:
                        kept += got
                        break
        return kept

    # ------------------------------------------------------------------
    def _station_inventory_path(self, inv: Any, net_code: str, sta_code: str) -> Path | None:
        """Write one station's response metadata to StationXML and return the path.

        The preprocessor takes a file path rather than an Inventory object, so the
        per-station subset is cached on disk. This cache deliberately lives outside
        the scratch directory: scratch is purged after every event, while a station's
        response is reused by every event it records.
        """
        self.inventory_dir.mkdir(parents=True, exist_ok=True)
        path = self.inventory_dir / f"{net_code}.{sta_code}.xml"
        if path.exists():
            return path
        try:
            sub = inv.select(network=net_code, station=sta_code)
            if len(sub) == 0:
                return None
            sub.write(str(path), format="STATIONXML")
            return path
        except Exception as exc:
            log.warning(
                "inventory_write_failed", network=net_code, station=sta_code, error=str(exc)
            )
            return None

    # ------------------------------------------------------------------
    def _fetch_and_featurise(
        self,
        client: Any,
        event_id: str,
        ev: pd.Series,
        net_code: str,
        sta: Any,
        chan: str,
        origin: UTCDateTime,
        lat: float,
        lon: float,
        depth: float,
        rows: list[dict[str, Any]],
        windows: list[np.ndarray],
        inv_path: Path | None = None,
    ) -> int:
        """Fetch one trace, featurise it, and discard the raw bytes. 1 on success."""
        if self._cache_mb() > self.cache_cap_mb:
            self._purge_scratch()

        path = self.scratch_dir / f"{event_id}.{net_code}.{sta.code}.mseed"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            st = client.get_waveforms(
                network=net_code,
                station=sta.code,
                location="*",
                channel=chan,
                starttime=origin + self.pre_origin_s,
                endtime=origin + self.post_origin_s,
            )
            st.write(str(path), format="MSEED")
        except (FDSNNoDataException, FDSNException, Exception):
            return 0

        try:
            p_arr = self.preprocessor._estimate_p_arrival(
                origin, lat, lon, depth, sta.latitude, sta.longitude
            )
            if p_arr is None:
                return 0

            stream, qc = self.preprocessor.process(
                mseed_path=path,
                event_id=event_id,
                event_lat=lat,
                event_lon=lon,
                event_depth_km=depth,
                origin_time=origin.isoformat(),
                station_lat=sta.latitude,
                station_lon=sta.longitude,
                stationxml_path=inv_path,
            )
            if stream is None or qc.status.startswith("fail"):
                return 0
            # An uncorrected trace is still in raw counts, so its amplitude and
            # spectral features describe the instrument as much as the source.
            # Mixing those with corrected traces is what lets a model identify
            # the recording station instead of the event type.
            if self.require_response and qc.is_uncorrected:
                return 0

            window = self._extract_window(stream, p_arr)
            if window is None:
                return 0

            # Velocity traces sit around 1e-6 m/s, far below float16's smallest
            # normal value (~6e-5), so storing them raw would underflow to zero.
            # Normalise to unit peak and carry the scale as a feature: the
            # amplitude is real information the magnitude head needs.
            peak = float(np.max(np.abs(window))) if window.size else 0.0
            if not np.isfinite(peak) or peak <= 0.0:
                return 0
            window = window / peak

            s_arr = self._estimate_s_arrival(origin, lat, lon, depth, sta.latitude, sta.longitude)
            feats = self.extractor.extract(
                stream=stream,
                p_arrival_utc=p_arr.isoformat(),
                s_arrival_utc=s_arr.isoformat() if s_arr else None,
                event_id=event_id,
            )

            dist_m, az, _ = gps2dist_azimuth(lat, lon, sta.latitude, sta.longitude)
            rows.append(
                {
                    "event_id": event_id,
                    "network": net_code,
                    "station": sta.code,
                    "channel": chan,
                    "latitude": lat,
                    "longitude": lon,
                    "depth_km": depth,
                    "magnitude": float(ev["magnitude"]),
                    "class_label": ev["class_label"],
                    "event_subtype": ev.get("event_subtype"),
                    "source": ev.get("source", "comcat"),
                    "epicentral_distance_km": dist_m / 1000.0,
                    "azimuth_deg": az,
                    "snr_db": qc.snr_db,
                    "is_uncorrected": qc.is_uncorrected,
                    "is_synthetic": False,
                    # Peak velocity (m/s) divided out of the stored window.
                    "window_scale": peak,
                    "log_window_scale": float(np.log10(peak)),
                    "window_index": len(windows),
                    **feats,
                }
            )
            windows.append(window)
            return 1
        finally:
            # The raw bytes are never needed again.
            path.unlink(missing_ok=True)
