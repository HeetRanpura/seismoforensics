"""
Waveform retrieval for seismoforensics.

For each event in the catalog, this module:
1. Finds candidate seismic stations within a configurable radius using
   the EarthScope FDSN station client.
2. Retrieves raw waveforms (miniSEED) via ``get_waveforms`` and caches
   them locally — avoiding redundant network round-trips on re-runs.
3. Computes epicentral distance and azimuth for each event-station pair.
4. Writes a per-run ``retrieval_log.csv`` that tracks success / failure /
   skip outcomes for every event–station pair so the data-loss rate is
   always visible.

Engineering notes:
- ``Client("EARTHSCOPE")`` is used for waveform+station queries.
  The old ``Client("IRIS")`` alias still redirects with a deprecation warning
  (as of ObsPy ≥ 1.4); new code uses "EARTHSCOPE" directly.
- The cache is keyed on ``(event_id, network, station, location, channel)``;
  if the miniSEED file exists, the network call is skipped entirely (resumable).
- All FDSN calls are wrapped in retry+backoff (same scheme as catalog.py).
- UTC is enforced for all time arithmetic.

Usage::

    from seismoforensics.data.waveforms import WaveformFetcher
    import pandas as pd, yaml

    with open("configs/data.yaml") as f:
        cfg = yaml.safe_load(f)

    catalog_df = pd.read_parquet("data/catalogs/catalog_2024-01-01_abc123.parquet")
    fetcher = WaveformFetcher(cfg["waveforms"])
    log_df = fetcher.fetch_all(catalog_df)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client, RoutingClient
from obspy.clients.fdsn.header import FDSNException, FDSNNoDataException
from obspy.geodetics.base import gps2dist_azimuth

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class WaveformRecord:
    """Metadata for one retrieved (or attempted) waveform.

    Attributes:
        event_id: USGS event identifier.
        network: FDSN network code.
        station: FDSN station code.
        location: FDSN location code.
        channel: FDSN channel code.
        station_lat: Station latitude (degrees).
        station_lon: Station longitude (degrees).
        epicentral_distance_km: Great-circle distance from event to station (km).
        azimuth_deg: Event-to-station azimuth (degrees from North).
        mseed_path: Absolute path to cached miniSEED file (or None if failed).
        status: "success" | "skipped_cached" | "no_data" | "error".
        reason: Human-readable reason string if status is not "success".
    """

    event_id: str
    network: str
    station: str
    location: str
    channel: str
    station_lat: float
    station_lon: float
    epicentral_distance_km: float
    azimuth_deg: float
    mseed_path: str | None
    status: str
    reason: str | None


# ---------------------------------------------------------------------------
# Waveform fetcher
# ---------------------------------------------------------------------------
class WaveformFetcher:
    """Retrieve and cache seismic waveforms from EarthScope FDSN.

    Args:
        config: Dictionary loaded from ``configs/data.yaml`` → ``waveforms``
            section.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.client_name: str = config.get("client", "EARTHSCOPE")
        # Federated routing (e.g. "iris-federator", "eida-routing"). When set, a
        # single RoutingClient resolves every event to whichever data center
        # holds nearby stations — the mechanism for global coverage. When null,
        # the primary client is used, with `fallback_clients` tried in order.
        self.routing: str | None = config.get("routing")
        self.fallback_clients: list[str] = config.get("fallback_clients", [])
        self.radius_km: float = config.get("station_radius_km", 200.0)
        self.channels: list[str] = config.get("channels", ["BH?", "HH?"])
        self.pre_origin_s: float = config.get("pre_origin_s", -30.0)
        self.post_origin_s: float = config.get("post_origin_s", 300.0)
        self.raw_dir = Path(config.get("raw_dir", "data/raw"))
        self.max_stations: int = config.get("max_stations_per_event", 5)
        self.max_retries: int = config.get("max_retries", 5)
        self.retry_backoff: float = config.get("retry_backoff_base", 2.0)

    # ------------------------------------------------------------------
    def fetch_all(self, catalog: pd.DataFrame) -> pd.DataFrame:
        """Fetch waveforms for every event in the catalog.

        Args:
            catalog: DataFrame from :class:`~seismoforensics.data.catalog.CatalogFetcher`.
                Must contain columns: ``event_id``, ``origin_time_utc``,
                ``latitude``, ``longitude``.

        Returns:
            DataFrame of :class:`WaveformRecord` rows — the retrieval log.
            Also written to ``data/raw/retrieval_log.csv``.
        """
        clients = self._build_clients()
        records: list[WaveformRecord] = []

        for _, row in catalog.iterrows():
            event_records = self._fetch_event(clients, row)
            records.extend(event_records)

        log_df = pd.DataFrame([r.__dict__ for r in records])
        self._save_retrieval_log(log_df)

        n_ok = int((log_df["status"].isin(["success", "skipped_cached"])).sum())
        n_fail = int((log_df["status"].isin(["no_data", "error"])).sum())
        log.info(
            "waveform_fetch_complete",
            n_total=len(log_df),
            n_ok=n_ok,
            n_failed=n_fail,
            drop_rate=round(n_fail / max(len(log_df), 1), 3),
        )
        return log_df

    # ------------------------------------------------------------------
    def _build_clients(self) -> list[Any]:
        """Construct the ordered list of FDSN clients to try per event.

        Returns a single :class:`RoutingClient` when ``routing`` is configured
        (it federates internally), otherwise the primary :class:`Client` followed
        by each ``fallback_clients`` entry.
        """
        if self.routing:
            log.info("waveform_routing_enabled", router=self.routing)
            return [RoutingClient(self.routing)]
        clients: list[Any] = [Client(self.client_name)]
        for name in self.fallback_clients:
            try:
                clients.append(Client(name))
            except Exception as exc:  # unknown/unreachable provider — skip
                log.warning("fallback_client_init_failed", client=name, error=str(exc))
        return clients

    # ------------------------------------------------------------------
    def _fetch_event(self, clients: list[Any], row: pd.Series) -> list[WaveformRecord]:
        """Fetch waveforms for a single catalog event.

        Tries each client in order until one yields candidate stations, so an
        event anywhere on Earth resolves to a data center that holds its data.

        Args:
            clients: Ordered FDSN clients (routing or primary + fallbacks).
            row: A single row from the catalog DataFrame.

        Returns:
            List of :class:`WaveformRecord` (one per station attempt).
        """
        event_id: str = row["event_id"]
        # Normalise via pandas first: the value may be a tz-aware pandas
        # Timestamp (read back from Parquet), a datetime, or an ISO string.
        # UTCDateTime cannot parse pandas' "YYYY-MM-DD HH:MM:SS+00:00" repr
        # directly, so hand it a real datetime object.
        origin_time = UTCDateTime(pd.Timestamp(row["origin_time_utc"]).to_pydatetime())
        event_lat: float = float(row["latitude"])
        event_lon: float = float(row["longitude"])

        t_start = origin_time + self.pre_origin_s
        t_end = origin_time + self.post_origin_s

        # Find candidate stations — first client that returns any wins.
        client = None
        inventory = None
        for candidate in clients:
            try:
                inv = self._get_stations_near(candidate, event_lat, event_lon, origin_time)
            except Exception as exc:
                log.warning("station_search_failed", event_id=event_id, error=str(exc))
                continue
            if len(inv.get_contents().get("stations", [])) > 0:
                client, inventory = candidate, inv
                break
        if inventory is None:
            log.warning("no_stations_any_client", event_id=event_id)
            return []

        records: list[WaveformRecord] = []
        n_retrieved = 0

        for network in inventory:
            if n_retrieved >= self.max_stations:
                break
            for station in network:
                if n_retrieved >= self.max_stations:
                    break

                dist_m, az, _ = gps2dist_azimuth(
                    event_lat,
                    event_lon,
                    station.latitude,
                    station.longitude,
                )
                dist_km = dist_m / 1000.0

                # Try each channel in priority order
                for channel_glob in self.channels:
                    record = self._fetch_waveform(
                        client=client,
                        event_id=event_id,
                        network=network.code,
                        station=station.code,
                        location="*",
                        channel=channel_glob,
                        t_start=t_start,
                        t_end=t_end,
                        station_lat=station.latitude,
                        station_lon=station.longitude,
                        dist_km=dist_km,
                        azimuth=az,
                    )
                    records.append(record)
                    if record.status in ("success", "skipped_cached"):
                        n_retrieved += 1
                        break  # got data for this station; move to the next

        return records

    # ------------------------------------------------------------------
    def _get_stations_near(
        self,
        client: Any,
        lat: float,
        lon: float,
        time: UTCDateTime,
    ) -> Any:
        """Query FDSN for stations within the configured radius.

        Args:
            client: Initialised FDSN client.
            lat: Event latitude.
            lon: Event longitude.
            time: Event origin time (used to filter active stations).

        Returns:
            ObsPy :class:`~obspy.core.inventory.inventory.Inventory`.
        """
        # Convert km radius to degrees (approximate; 1° ≈ 111.19 km)
        radius_deg = self.radius_km / 111.19
        channel_str = ",".join(self.channels)
        return client.get_stations(
            latitude=lat,
            longitude=lon,
            maxradius=radius_deg,
            channel=channel_str,
            starttime=time - 60,
            endtime=time + self.post_origin_s + 60,
            level="station",
        )

    # ------------------------------------------------------------------
    def _fetch_waveform(
        self,
        client: Any,
        event_id: str,
        network: str,
        station: str,
        location: str,
        channel: str,
        t_start: UTCDateTime,
        t_end: UTCDateTime,
        station_lat: float,
        station_lon: float,
        dist_km: float,
        azimuth: float,
    ) -> WaveformRecord:
        """Retrieve (or load from cache) a single waveform.

        Args:
            client: Initialised FDSN client.
            event_id: USGS event identifier.
            network: FDSN network code.
            station: FDSN station code.
            location: FDSN location code (may include wildcards).
            channel: FDSN channel code (may include glob ``?``).
            t_start: Waveform start time (UTC).
            t_end: Waveform end time (UTC).
            station_lat: Station latitude.
            station_lon: Station longitude.
            dist_km: Epicentral distance (km).
            azimuth: Event-to-station azimuth (degrees).

        Returns:
            A :class:`WaveformRecord` with status set appropriately.
        """
        # Determine cache path
        safe_channel = channel.replace("?", "x")
        mseed_path = self.raw_dir / event_id / f"{network}.{station}.{safe_channel}.mseed"

        # Cache hit: skip network call
        if mseed_path.exists():
            return WaveformRecord(
                event_id=event_id,
                network=network,
                station=station,
                location=location,
                channel=channel,
                station_lat=station_lat,
                station_lon=station_lon,
                epicentral_distance_km=dist_km,
                azimuth_deg=azimuth,
                mseed_path=str(mseed_path),
                status="skipped_cached",
                reason=None,
            )

        # Network call with retry
        for attempt in range(self.max_retries):
            try:
                stream = client.get_waveforms(
                    network=network,
                    station=station,
                    location=location,
                    channel=channel,
                    starttime=t_start,
                    endtime=t_end,
                )
                mseed_path.parent.mkdir(parents=True, exist_ok=True)
                stream.write(str(mseed_path), format="MSEED")
                log.info(
                    "waveform_retrieved",
                    event_id=event_id,
                    network=network,
                    station=station,
                    channel=channel,
                    dist_km=round(dist_km, 1),
                )
                return WaveformRecord(
                    event_id=event_id,
                    network=network,
                    station=station,
                    location=location,
                    channel=channel,
                    station_lat=station_lat,
                    station_lon=station_lon,
                    epicentral_distance_km=dist_km,
                    azimuth_deg=azimuth,
                    mseed_path=str(mseed_path),
                    status="success",
                    reason=None,
                )

            except FDSNNoDataException:
                log.info(
                    "waveform_no_data",
                    event_id=event_id,
                    network=network,
                    station=station,
                    channel=channel,
                )
                return WaveformRecord(
                    event_id=event_id,
                    network=network,
                    station=station,
                    location=location,
                    channel=channel,
                    station_lat=station_lat,
                    station_lon=station_lon,
                    epicentral_distance_km=dist_km,
                    azimuth_deg=azimuth,
                    mseed_path=None,
                    status="no_data",
                    reason="FDSNNoDataException",
                )

            except FDSNException as exc:
                wait = self.retry_backoff**attempt
                log.warning(
                    "waveform_fdsn_error",
                    event_id=event_id,
                    network=network,
                    station=station,
                    channel=channel,
                    attempt=attempt + 1,
                    max_retries=self.max_retries,
                    wait_s=wait,
                    error=str(exc),
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                else:
                    return WaveformRecord(
                        event_id=event_id,
                        network=network,
                        station=station,
                        location=location,
                        channel=channel,
                        station_lat=station_lat,
                        station_lon=station_lon,
                        epicentral_distance_km=dist_km,
                        azimuth_deg=azimuth,
                        mseed_path=None,
                        status="error",
                        reason=str(exc),
                    )

            except Exception as exc:
                log.error(
                    "waveform_unexpected_error",
                    event_id=event_id,
                    network=network,
                    station=station,
                    error=str(exc),
                )
                return WaveformRecord(
                    event_id=event_id,
                    network=network,
                    station=station,
                    location=location,
                    channel=channel,
                    station_lat=station_lat,
                    station_lon=station_lon,
                    epicentral_distance_km=dist_km,
                    azimuth_deg=azimuth,
                    mseed_path=None,
                    status="error",
                    reason=str(exc),
                )

        # Should not be reached
        return WaveformRecord(
            event_id=event_id,
            network=network,
            station=station,
            location=location,
            channel=channel,
            station_lat=station_lat,
            station_lon=station_lon,
            epicentral_distance_km=dist_km,
            azimuth_deg=azimuth,
            mseed_path=None,
            status="error",
            reason="exhausted_retries",
        )

    # ------------------------------------------------------------------
    def _save_retrieval_log(self, log_df: pd.DataFrame) -> None:
        """Append retrieval log to ``data/raw/retrieval_log.csv``."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.raw_dir / "retrieval_log.csv"
        if log_path.exists():
            log_df.to_csv(log_path, mode="a", header=False, index=False)
        else:
            log_df.to_csv(log_path, index=False)
        log.info("retrieval_log_saved", path=str(log_path))
