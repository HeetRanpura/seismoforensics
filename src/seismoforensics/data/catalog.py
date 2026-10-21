"""
Catalog acquisition for seismoforensics.

Queries the USGS ComCat (via ObsPy's FDSN event client) for labeled seismic
events (earthquake, explosion subtypes) and persists the results as a
timestamped Parquet snapshot.

Key design decisions documented here:
- Client: "USGS" (earthquake.usgs.gov/fdsnws/event/1/).
  EarthScope retired its FDSN event mirror in mid-2026; do NOT use
  Client("EARTHSCOPE") for catalog queries.
- Magnitude scale preference: Mw > Mww > Mwb > ML.  Events with only
  mb or Ms are flagged; conversion is applied if possible (see _normalise_magnitude).
- Explosion subtypes: collapsed to a single "explosion" label in `class_label`,
  but the original `event_subtype` string is retained for stratification.
- Depth QC: explosions at depth > `explosion_max_depth_km` are flagged as
  suspicious rather than silently dropped or accepted.
- Reproducibility: every snapshot records catalog_pull_date and a
  query_hash so the exact query that produced it can be re-run.

Usage::

    from seismoforensics.data.catalog import CatalogFetcher
    import yaml

    with open("configs/data.yaml") as f:
        cfg = yaml.safe_load(f)

    fetcher = CatalogFetcher(cfg["catalog"])
    df = fetcher.fetch()
    fetcher.save(df, "data/catalogs/")
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNException, FDSNNoDataException

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Magnitude type constants
# ---------------------------------------------------------------------------
# Preferred magnitude type ordering (Section 9 / configs/data.yaml).
# Index 0 = most preferred.
DEFAULT_PREFERRED_MAG_TYPES: list[str] = ["Mw", "Mww", "Mwb", "ML"]

# Explosion event type strings used across catalogs (USGS ComCat + ISC + others).
# ISC and national catalogs spell these differently from USGS, so we accept the
# union and harmonise below (see _harmonise_event_type).
EXPLOSION_EVENTTYPES: frozenset[str] = frozenset(
    [
        # USGS ComCat
        "quarry blast",
        "mining explosion",
        "chemical explosion",
        "nuclear explosion",
        "explosion",
        "experimental explosion",
        # ISC bulletin variants
        "known mine explosion",
        "known chemical explosion",
        "known nuclear explosion",
        "known experimental explosion",
        "mine explosion",
        "industrial explosion",
        "quarry",
        "suspected mine explosion",
        "suspected nuclear explosion",
    ]
)

EARTHQUAKE_EVENTTYPES: frozenset[str] = frozenset(
    ["earthquake", "known earthquake", "suspected earthquake"]
)

# Map a raw catalog event-type string to a canonical subtype so that
# provenance-specific spellings collapse consistently. Applied only to strings
# already recognised as explosions via EXPLOSION_EVENTTYPES.
_SUBTYPE_CANONICAL: dict[str, str] = {
    "known mine explosion": "mining explosion",
    "mine explosion": "mining explosion",
    "suspected mine explosion": "mining explosion",
    "known chemical explosion": "chemical explosion",
    "known nuclear explosion": "nuclear explosion",
    "suspected nuclear explosion": "nuclear explosion",
    "known experimental explosion": "experimental explosion",
    "quarry": "quarry blast",
}


def _harmonise_event_type(raw: str) -> str:
    """Normalise a raw event-type string to a canonical subtype label.

    Cross-catalog spellings (ISC's "known mine explosion" vs. USGS's
    "mining explosion") are collapsed so that ``event_subtype`` is consistent
    regardless of which provider an event came from. Non-explosion strings are
    returned unchanged (lower-cased).
    """
    key = raw.strip().lower()
    return _SUBTYPE_CANONICAL.get(key, key)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class CatalogEntry:
    """A single seismic event record from the USGS catalog.

    Attributes:
        event_id: USGS event identifier (e.g. "us7000abc1").
        origin_time_utc: Origin time as a timezone-aware UTC datetime.
        latitude: Event epicenter latitude (degrees).
        longitude: Event epicenter longitude (degrees).
        depth_km: Hypocentral depth (km).
        magnitude: Preferred magnitude value.
        magnitude_type: Normalised magnitude scale (e.g. "Mw", "ML").
        magnitude_type_raw: Original magnitude type string from catalog.
        event_type: Raw eventtype string from USGS (e.g. "earthquake",
            "quarry blast").
        class_label: Binary class: "earthquake" or "explosion".
        event_subtype: Original explosion subtype (None for earthquakes).
        depth_suspicious: True if labeled explosion with depth > threshold.
        magnitude_type_nonstandard: True if magnitude type is not in the
            preferred list (mb, Ms, etc.).
        catalog_pull_date: UTC date when this snapshot was fetched.
        query_hash: SHA-256 hash of the query parameters for traceability.
        source: Provenance tag for the originating catalog/dataset
            (e.g. "comcat", "isc", "iaspei_gt", "seisbench:PNW"). Used for
            cross-source dedup and auditing — NOT a model feature.
    """

    event_id: str
    origin_time_utc: datetime
    latitude: float
    longitude: float
    depth_km: float
    magnitude: float
    magnitude_type: str
    magnitude_type_raw: str
    event_type: str
    class_label: str
    event_subtype: str | None
    depth_suspicious: bool
    magnitude_type_nonstandard: bool
    catalog_pull_date: str
    query_hash: str
    source: str = "comcat"


# ---------------------------------------------------------------------------
# Magnitude normalisation
# ---------------------------------------------------------------------------
def _normalise_magnitude(
    magnitude: Any,
    magnitude_type_raw: str,
    preferred_types: list[str],
) -> tuple[float, str, bool]:
    """Normalise a catalog magnitude to the preferred scale.

    If the raw type is not in *preferred_types*, the value is still stored
    but ``nonstandard`` is flagged True so downstream code can decide whether
    to use/convert/exclude the event.

    Args:
        magnitude: Raw magnitude value (float or numeric).
        magnitude_type_raw: Original magnitude type string from the catalog.
        preferred_types: Ordered list of acceptable magnitude type strings.

    Returns:
        Tuple of (magnitude_value, normalised_type_string, is_nonstandard).
    """
    mag_val = float(magnitude) if magnitude is not None else float("nan")
    raw = str(magnitude_type_raw).strip() if magnitude_type_raw else "unknown"

    # Case-insensitive match against preferred list
    raw_lower = raw.lower()
    for preferred in preferred_types:
        if preferred.lower() == raw_lower:
            return mag_val, preferred, False

    # Not in preferred list — flag it
    log.warning(
        "magnitude_type_nonstandard",
        magnitude_type_raw=raw,
        magnitude=mag_val,
        preferred_types=preferred_types,
    )
    return mag_val, raw, True


# ---------------------------------------------------------------------------
# Query hash for reproducibility
# ---------------------------------------------------------------------------
def _compute_query_hash(params: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash of query parameters."""
    canonical = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _extract_event_id(resource_id: str) -> str:
    """Pull the bare event id out of an ObsPy/FDSN resource identifier.

    FDSN resource ids come in two shapes. The clean form ends in the id itself
    (``.../event/1/query/us7000abc1`` → ``us7000abc1``). Some providers instead
    return a query URL (``.../query?eventid=rusms00004803&format=quakeml``); a
    naive ``split("/")[-1]`` would then keep the whole query string. This
    prefers the ``eventid=`` value when present, otherwise takes the last path
    segment and strips any trailing ``?query...``.

    Args:
        resource_id: ``str(event.resource_id)``.

    Returns:
        The bare event id, e.g. ``"rusms00004803"`` or ``"us7000abc1"``.
    """
    text = str(resource_id)
    if "eventid=" in text:
        return text.split("eventid=", 1)[1].split("&", 1)[0]
    last = text.split("/")[-1]
    return last.split("?", 1)[0]


# ---------------------------------------------------------------------------
# Main fetcher
# ---------------------------------------------------------------------------
class CatalogFetcher:
    """Fetch and persist a labeled seismic event catalog from USGS ComCat.

    Args:
        config: Dictionary loaded from ``configs/data.yaml`` → ``catalog``
            section.

    Example::

        fetcher = CatalogFetcher(cfg["catalog"])
        df = fetcher.fetch()
        fetcher.save(df, "data/catalogs/")
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.client_name: str = config.get("client", "USGS")
        self.source: str = config.get("source", self.client_name.lower())
        self.starttime = UTCDateTime(config["starttime"])
        self.endtime = UTCDateTime(config["endtime"])
        self.minlat: float = config["minlatitude"]
        self.maxlat: float = config["maxlatitude"]
        self.minlon: float = config["minlongitude"]
        self.maxlon: float = config["maxlongitude"]
        self.minmag: float = config.get("minmagnitude", 2.0)
        self.maxmag: float = config.get("maxmagnitude", 8.5)
        self.eventtypes: list[str] = config.get("eventtypes", ["earthquake"])
        self.fdsn_limit: int = config.get("fdsn_limit", 10000)
        self.max_retries: int = config.get("max_retries", 5)
        self.retry_backoff: float = config.get("retry_backoff_base", 2.0)
        self.explosion_max_depth_km: float = config.get("explosion_max_depth_km", 20.0)
        self.preferred_mag_types: list[str] = config.get(
            "preferred_magnitude_types", DEFAULT_PREFERRED_MAG_TYPES
        )
        self.collapse_subtypes: bool = config.get("collapse_explosion_subtypes", True)
        # Some providers (notably ISC) reject the FDSN `eventtype` parameter.
        # When this is set, the query omits `eventtype` entirely and the results
        # are filtered on the parsed event type instead. One request is issued
        # rather than one per type.
        self.client_side_eventtype_filter: bool = config.get("client_side_eventtype_filter", False)

        self._pull_date = datetime.now(tz=UTC).date().isoformat()
        self._query_hash = _compute_query_hash(
            {
                "client": self.client_name,
                "starttime": str(self.starttime),
                "endtime": str(self.endtime),
                "minlat": self.minlat,
                "maxlat": self.maxlat,
                "minlon": self.minlon,
                "maxlon": self.maxlon,
                "minmag": self.minmag,
                "maxmag": self.maxmag,
                "eventtypes": sorted(self.eventtypes),
            }
        )

    # ------------------------------------------------------------------
    def fetch(self) -> pd.DataFrame:
        """Pull events from USGS and return as a :class:`pd.DataFrame`.

        Fetches in per-eventtype batches (USGS does not support multiple
        event-type filters in a single request).

        Returns:
            DataFrame with one row per event, schema defined by
            :class:`CatalogEntry`.

        Raises:
            RuntimeError: If the USGS endpoint is unreachable after all retries.
        """
        client = Client(self.client_name)
        all_entries: list[CatalogEntry] = []

        if self.client_side_eventtype_filter:
            return self._fetch_unfiltered(client)

        for event_type in self.eventtypes:
            log.info("catalog_fetch_start", event_type=event_type, client=self.client_name)
            catalog = self._fetch_with_retry(client, event_type)
            if catalog is None:
                log.warning("catalog_fetch_no_data", event_type=event_type)
                continue

            for event in catalog:
                entry = self._parse_event(event, event_type)
                if entry is not None:
                    all_entries.append(entry)

            log.info(
                "catalog_fetch_done",
                event_type=event_type,
                n_fetched=len(catalog),
                n_parsed=sum(1 for e in all_entries if e.event_type == event_type),
            )

        if not all_entries:
            log.warning("catalog_fetch_empty", query_hash=self._query_hash)
            return pd.DataFrame()

        df = pd.DataFrame([e.__dict__ for e in all_entries])
        df = df.drop_duplicates(subset=["event_id"])
        log.info(
            "catalog_assembled",
            n_total=len(df),
            n_earthquakes=int((df["class_label"] == "earthquake").sum()),
            n_explosions=int((df["class_label"] == "explosion").sum()),
            n_suspicious=int(df["depth_suspicious"].sum()),
            query_hash=self._query_hash,
        )
        return df

    # ------------------------------------------------------------------
    def _fetch_unfiltered(self, client: Client) -> pd.DataFrame:
        """Fetch without an ``eventtype`` filter, then filter on parsed types.

        For providers whose FDSN implementation rejects ``eventtype`` (ISC).
        One request is issued for the whole box; every event is parsed and only
        those whose harmonised type is in ``self.eventtypes`` are kept.

        Returns:
            DataFrame in the same schema as :meth:`fetch`.
        """
        wanted = {_harmonise_event_type(t) for t in self.eventtypes}
        log.info("catalog_fetch_start_unfiltered", client=self.client_name, wanted=sorted(wanted))
        catalog = self._fetch_with_retry(client, event_type=None)
        if catalog is None:
            return pd.DataFrame()

        entries: list[CatalogEntry] = []
        for event in catalog:
            raw = str(event.event_type or "").strip().lower()
            if _harmonise_event_type(raw) not in wanted:
                continue
            entry = self._parse_event(event, raw or "earthquake")
            if entry is not None:
                entries.append(entry)

        if not entries:
            log.warning("catalog_fetch_empty_unfiltered", n_scanned=len(catalog))
            return pd.DataFrame()

        df = pd.DataFrame([e.__dict__ for e in entries]).drop_duplicates(subset=["event_id"])
        log.info(
            "catalog_assembled",
            n_scanned=len(catalog),
            n_total=len(df),
            n_earthquakes=int((df["class_label"] == "earthquake").sum()),
            n_explosions=int((df["class_label"] == "explosion").sum()),
            query_hash=self._query_hash,
        )
        return df

    # ------------------------------------------------------------------
    def _fetch_with_retry(self, client: Client, event_type: str | None) -> Any | None:
        """Fetch catalog for a single event type with exponential backoff.

        ``event_type=None`` omits the ``eventtype`` parameter entirely, for
        providers that do not implement it.
        """
        kwargs: dict[str, Any] = {
            "starttime": self.starttime,
            "endtime": self.endtime,
            "minlatitude": self.minlat,
            "maxlatitude": self.maxlat,
            "minlongitude": self.minlon,
            "maxlongitude": self.maxlon,
            "minmagnitude": self.minmag,
            "maxmagnitude": self.maxmag,
            "limit": self.fdsn_limit,
            "orderby": "time",
        }
        if event_type is not None:
            kwargs["eventtype"] = event_type

        for attempt in range(self.max_retries):
            try:
                return client.get_events(**kwargs)
            except FDSNNoDataException:
                log.info("catalog_no_data", event_type=event_type)
                return None
            except FDSNException as exc:
                wait = self.retry_backoff**attempt
                log.warning(
                    "catalog_fdsn_error",
                    event_type=event_type,
                    attempt=attempt + 1,
                    max_retries=self.max_retries,
                    wait_s=wait,
                    error=str(exc),
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                else:
                    raise RuntimeError(
                        f"USGS FDSN request for '{event_type}' failed after "
                        f"{self.max_retries} attempts."
                    ) from exc
        return None

    # ------------------------------------------------------------------
    def _parse_event(self, event: Any, fetched_as_type: str) -> CatalogEntry | None:
        """Parse an ObsPy :class:`~obspy.core.event.Event` into a :class:`CatalogEntry`.

        Args:
            event: ObsPy Event object.
            fetched_as_type: The eventtype string used in the FDSN query.

        Returns:
            A :class:`CatalogEntry`, or ``None`` if the event is unparseable.
        """
        try:
            origin = event.preferred_origin() or event.origins[0]
            magnitude_obj = event.preferred_magnitude() or (
                event.magnitudes[0] if event.magnitudes else None
            )
        except (IndexError, AttributeError):
            log.warning("event_parse_failed", event_id=str(event.resource_id))
            return None

        # Event ID
        event_id = _extract_event_id(str(event.resource_id))

        # Origin time — enforce UTC
        origin_time = origin.time.datetime.replace(tzinfo=UTC)

        # Depth (may be None for some catalog entries)
        depth_km = (origin.depth / 1000.0) if origin.depth is not None else float("nan")

        # Magnitude
        if magnitude_obj is not None:
            mag_val, mag_type, nonstandard = _normalise_magnitude(
                magnitude_obj.mag,
                str(magnitude_obj.magnitude_type or "unknown"),
                self.preferred_mag_types,
            )
            mag_raw = str(magnitude_obj.magnitude_type or "unknown")
        else:
            log.warning("event_no_magnitude", event_id=event_id)
            mag_val, mag_type, mag_raw, nonstandard = float("nan"), "unknown", "unknown", True

        # Event type resolution
        raw_event_type = str(event.event_type or fetched_as_type).strip().lower()

        if raw_event_type in EARTHQUAKE_EVENTTYPES:
            class_label = "earthquake"
            event_subtype = None
        elif raw_event_type in EXPLOSION_EVENTTYPES or raw_event_type == fetched_as_type.lower():
            canonical_subtype = _harmonise_event_type(raw_event_type)
            class_label = "explosion" if self.collapse_subtypes else canonical_subtype
            event_subtype = canonical_subtype
        else:
            # Ambiguous / unexpected event type — keep, flag for review
            log.warning(
                "event_type_ambiguous",
                event_id=event_id,
                event_type=raw_event_type,
            )
            class_label = raw_event_type
            event_subtype = raw_event_type

        # Depth suspicion flag for explosions
        depth_suspicious = (
            class_label == "explosion"
            and not np.isnan(depth_km)
            and depth_km > self.explosion_max_depth_km
        )
        if depth_suspicious:
            log.warning(
                "suspicious_explosion_depth",
                event_id=event_id,
                depth_km=depth_km,
                threshold_km=self.explosion_max_depth_km,
            )

        return CatalogEntry(
            event_id=event_id,
            origin_time_utc=origin_time,
            latitude=float(origin.latitude),
            longitude=float(origin.longitude),
            depth_km=depth_km,
            magnitude=mag_val,
            magnitude_type=mag_type,
            magnitude_type_raw=mag_raw,
            event_type=raw_event_type,
            class_label=class_label,
            event_subtype=event_subtype,
            depth_suspicious=depth_suspicious,
            magnitude_type_nonstandard=nonstandard,
            catalog_pull_date=self._pull_date,
            query_hash=self._query_hash,
            source=self.source,
        )

    # ------------------------------------------------------------------
    def save(self, df: pd.DataFrame, output_dir: str | Path) -> Path:
        """Persist the catalog snapshot as Parquet.

        The filename embeds the pull date and query hash so every snapshot
        is traceable.  Old snapshots are never overwritten — a new file is
        created each run.

        Args:
            df: DataFrame returned by :meth:`fetch`.
            output_dir: Directory to write the Parquet file (created if needed).

        Returns:
            Path to the written Parquet file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        filename = f"catalog_{self._pull_date}_{self._query_hash}.parquet"
        out_path = output_dir / filename
        df.to_parquet(out_path, index=False)
        log.info("catalog_saved", path=str(out_path), n_rows=len(df))
        return out_path


# ---------------------------------------------------------------------------
# Multi-provider / multi-region fetcher
# ---------------------------------------------------------------------------
# Keys that are shared across every provider × region expansion. Provider- and
# region-specific keys override these when building each sub-fetcher config.
_SHARED_CATALOG_KEYS: tuple[str, ...] = (
    "starttime",
    "endtime",
    "minmagnitude",
    "maxmagnitude",
    "eventtypes",
    "fdsn_limit",
    "max_retries",
    "retry_backoff_base",
    "explosion_max_depth_km",
    "preferred_magnitude_types",
    "collapse_explosion_subtypes",
    "output_dir",
    "minlatitude",
    "maxlatitude",
    "minlongitude",
    "maxlongitude",
)


class MultiCatalogFetcher:
    """Fetch from several FDSN event providers over several regions.

    Expands the ``providers`` × ``regions`` grid from the ``catalog`` config and
    runs one :class:`CatalogFetcher` per combination, concatenating the results
    into a single DataFrame that carries a ``source`` provenance column.

    Backward compatible: if the config has no ``providers`` key, this delegates
    to a single :class:`CatalogFetcher` built from the top-level keys — i.e. the
    original single-provider behaviour is preserved exactly.

    Cross-source de-duplication is intentionally NOT done here; feed the output
    to :func:`seismoforensics.data.merge.merge_catalogs`, which resolves the same
    physical event appearing in multiple catalogs.

    Args:
        config: The ``catalog`` section of ``configs/data.yaml``.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.providers: list[dict[str, Any]] = config.get("providers", [])
        self.regions: list[dict[str, Any]] = config.get("regions", [])

    def _build_sub_configs(self) -> list[dict[str, Any]]:
        """Expand providers × regions into per-fetcher config dicts."""
        shared = {k: self.cfg[k] for k in _SHARED_CATALOG_KEYS if k in self.cfg}

        # No providers configured → single-provider back-compat path.
        if not self.providers:
            return [
                dict(
                    shared,
                    client=self.cfg.get("client", "USGS"),
                    source=self.cfg.get("source", "comcat"),
                )
            ]

        # Default to one global region when none specified.
        regions = self.regions or [
            {
                "minlatitude": -90.0,
                "maxlatitude": 90.0,
                "minlongitude": -180.0,
                "maxlongitude": 180.0,
            }
        ]

        sub_configs: list[dict[str, Any]] = []
        for provider in self.providers:
            for region in regions:
                sub = dict(shared)
                sub.update(region)
                sub["client"] = provider["client"]
                sub["source"] = provider.get("source", provider["client"].lower())
                sub_configs.append(sub)
        return sub_configs

    def fetch(self) -> pd.DataFrame:
        """Fetch from every provider × region and concatenate the results.

        Returns:
            Concatenated DataFrame (one row per event per source). Empty
            per-provider results are skipped; a provider that raises after all
            retries is logged and skipped rather than aborting the whole pull.
        """
        frames: list[pd.DataFrame] = []
        for sub in self._build_sub_configs():
            fetcher = CatalogFetcher(sub)
            try:
                df = fetcher.fetch()
            except RuntimeError as exc:  # provider unreachable after retries
                log.warning(
                    "provider_fetch_failed",
                    client=sub.get("client"),
                    source=sub.get("source"),
                    error=str(exc),
                )
                continue
            if not df.empty:
                frames.append(df)

        if not frames:
            log.warning("multi_catalog_empty", n_sub_queries=len(self.providers))
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        log.info(
            "multi_catalog_assembled",
            n_total=len(combined),
            n_sources=combined["source"].nunique(),
            sources=sorted(combined["source"].unique().tolist()),
        )
        return combined
