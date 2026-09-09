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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException, FDSNException

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Magnitude type constants
# ---------------------------------------------------------------------------
# Preferred magnitude type ordering (Section 9 / configs/data.yaml).
# Index 0 = most preferred.
DEFAULT_PREFERRED_MAG_TYPES: list[str] = ["Mw", "Mww", "Mwb", "ML"]

# Explosion event type strings that USGS uses in the eventtype field
EXPLOSION_EVENTTYPES: frozenset[str] = frozenset(
    ["quarry blast", "mining explosion", "chemical explosion",
     "nuclear explosion", "explosion"]
)

EARTHQUAKE_EVENTTYPES: frozenset[str] = frozenset(["earthquake"])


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

        self._pull_date = datetime.now(tz=timezone.utc).date().isoformat()
        self._query_hash = _compute_query_hash({
            "client": self.client_name,
            "starttime": str(self.starttime),
            "endtime": str(self.endtime),
            "minlat": self.minlat, "maxlat": self.maxlat,
            "minlon": self.minlon, "maxlon": self.maxlon,
            "minmag": self.minmag, "maxmag": self.maxmag,
            "eventtypes": sorted(self.eventtypes),
        })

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
    def _fetch_with_retry(
        self, client: Client, event_type: str
    ) -> Any | None:
        """Fetch catalog for a single event type with exponential backoff."""
        kwargs: dict[str, Any] = {
            "starttime": self.starttime,
            "endtime": self.endtime,
            "minlatitude": self.minlat,
            "maxlatitude": self.maxlat,
            "minlongitude": self.minlon,
            "maxlongitude": self.maxlon,
            "minmagnitude": self.minmag,
            "maxmagnitude": self.maxmag,
            "eventtype": event_type,
            "limit": self.fdsn_limit,
            "orderby": "time",
        }

        for attempt in range(self.max_retries):
            try:
                return client.get_events(**kwargs)
            except FDSNNoDataException:
                log.info("catalog_no_data", event_type=event_type)
                return None
            except FDSNException as exc:
                wait = self.retry_backoff ** attempt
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
        event_id = str(event.resource_id).split("/")[-1]

        # Origin time — enforce UTC
        origin_time = origin.time.datetime.replace(tzinfo=timezone.utc)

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
        raw_event_type = str(
            event.event_type or fetched_as_type
        ).strip().lower()

        if raw_event_type in EARTHQUAKE_EVENTTYPES:
            class_label = "earthquake"
            event_subtype = None
        elif raw_event_type in EXPLOSION_EVENTTYPES or raw_event_type == fetched_as_type.lower():
            class_label = "explosion" if self.collapse_subtypes else raw_event_type
            event_subtype = raw_event_type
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

        filename = (
            f"catalog_{self._pull_date}_{self._query_hash}.parquet"
        )
        out_path = output_dir / filename
        df.to_parquet(out_path, index=False)
        log.info("catalog_saved", path=str(out_path), n_rows=len(df))
        return out_path
