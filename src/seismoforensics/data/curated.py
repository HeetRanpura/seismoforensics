"""
Curated ML-ready dataset loader (Tier 1) for seismoforensics.

Some datasets already bundle waveform + label and are distributed in SeisBench
format, so they need no FDSN catalog query or waveform download. The most
important is **PNW** (Curated Pacific Northwest AI-ready Seismic Dataset, Ni et
al. 2023): 65,384 analyst-verified events, 2002–2022, labeled with six event
types including ``explosion`` — the single largest source of explosion labels
for this project. STEAD and INSTANCE add earthquake/noise volume.

This module maps a SeisBench dataset's metadata table into the *same* catalog
schema produced by :class:`seismoforensics.data.catalog.CatalogEntry`, so the
merge / split / training stages treat curated events identically to
FDSN-sourced ones. Each row is tagged ``source="seisbench:<NAME>"``.

Design notes:
- ``seisbench`` is an optional dependency (the ``curated`` extra). It is
  imported lazily inside :meth:`SeisBenchLoader.load` so the rest of the
  pipeline — and the unit tests for the pure mapping logic — run without it.
- Event ids are namespaced (``pnw:<id>``) to avoid collisions with FDSN ids.
- Only ``source_type`` values present in ``label_map`` are kept; PNW's
  ``surface event`` / ``sonic boom`` / ``thunder`` / ``plane crash`` rows are
  dropped so only earthquake/explosion enter the binary task.
- **Waveform caveat:** SeisBench traces are already response-corrected and
  resampled by the dataset authors. If exported to miniSEED they must BYPASS the
  response-removal step in ``preprocessing.py`` (they carry no RESP metadata).
  Prefer feeding SeisBench arrays straight into feature extraction.

Usage::

    from seismoforensics.data.curated import SeisBenchLoader

    loader = SeisBenchLoader(cfg["curated_datasets"])
    catalog_df = loader.load()   # unified catalog rows for all configured sets
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

# SeisBench normalises metadata to a common ``source_*`` / ``trace_*`` schema.
# These are the columns we read, with graceful fallbacks handled in the mapper.
_META_LAT = "source_latitude_deg"
_META_LON = "source_longitude_deg"

# Candidate column names per field (SeisBench versions/datasets vary slightly).
_FIELD_CANDIDATES: dict[str, tuple[str, ...]] = {
    "event_id": ("source_id", "event_id"),
    "origin_time": ("source_origin_time", "trace_start_time"),
    "latitude": ("source_latitude_deg", "source_latitude"),
    "longitude": ("source_longitude_deg", "source_longitude"),
    "depth_km": ("source_depth_km", "source_depth_deg"),
    "magnitude": ("source_magnitude", "source_magnitude_preferred"),
    "magnitude_type": ("source_magnitude_type", "source_magnitude_type_preferred"),
    "event_type": ("source_type", "trace_category", "source_event_type"),
}


def _first_present(row: pd.Series, candidates: tuple[str, ...]) -> Any:
    """Return the first candidate column value that exists and is non-null."""
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            return row[col]
    return None


def metadata_to_catalog_df(
    meta: pd.DataFrame,
    dataset_name: str,
    label_map: dict[str, str],
    *,
    explosion_max_depth_km: float = 20.0,
    max_events: int | None = None,
    pull_date: str | None = None,
) -> pd.DataFrame:
    """Map a SeisBench metadata table to the seismoforensics catalog schema.

    Pure function (no SeisBench import) so it is unit-testable on a fake table.

    Args:
        meta: SeisBench dataset ``.metadata`` DataFrame.
        dataset_name: e.g. ``"PNW"`` — used for ``source`` and id namespacing.
        label_map: Maps a dataset ``source_type`` string to our ``class_label``
            (``"earthquake"`` / ``"explosion"``). Rows whose type is absent are
            dropped.
        explosion_max_depth_km: Depth QC threshold for the ``depth_suspicious``
            flag, mirroring the FDSN catalog fetcher.
        max_events: Optional cap (keeps the first N matching rows) for quick runs.
        pull_date: Override the recorded pull date (defaults to today, UTC).

    Returns:
        DataFrame with the ``CatalogEntry`` columns plus ``source``. Waveforms
        are not included here — they are read from the SeisBench store on demand.
    """
    source_tag = f"seisbench:{dataset_name}"
    pull = pull_date or datetime.now(tz=UTC).date().isoformat()
    label_map_lc = {k.lower(): v for k, v in label_map.items()}

    rows: list[dict[str, Any]] = []
    for _, m in meta.iterrows():
        raw_type = _first_present(m, _FIELD_CANDIDATES["event_type"])
        if raw_type is None:
            continue
        class_label = label_map_lc.get(str(raw_type).strip().lower())
        if class_label is None:
            continue  # e.g. surface event / sonic boom / noise → dropped

        raw_id = _first_present(m, _FIELD_CANDIDATES["event_id"])
        if raw_id is None:
            continue
        event_id = f"{dataset_name.lower()}:{raw_id}"

        depth_val = _first_present(m, _FIELD_CANDIDATES["depth_km"])
        depth_km = float(depth_val) if depth_val is not None else float("nan")
        mag_val = _first_present(m, _FIELD_CANDIDATES["magnitude"])
        magnitude = float(mag_val) if mag_val is not None else float("nan")
        mag_type = _first_present(m, _FIELD_CANDIDATES["magnitude_type"]) or "unknown"

        lat = _first_present(m, _FIELD_CANDIDATES["latitude"])
        lon = _first_present(m, _FIELD_CANDIDATES["longitude"])
        if lat is None or lon is None:
            continue

        subtype = str(raw_type).strip().lower() if class_label == "explosion" else None
        depth_suspicious = (
            class_label == "explosion"
            and not np.isnan(depth_km)
            and depth_km > explosion_max_depth_km
        )

        rows.append(
            {
                "event_id": event_id,
                "origin_time_utc": _first_present(m, _FIELD_CANDIDATES["origin_time"]),
                "latitude": float(lat),
                "longitude": float(lon),
                "depth_km": depth_km,
                "magnitude": magnitude,
                "magnitude_type": str(mag_type),
                "magnitude_type_raw": str(mag_type),
                "event_type": str(raw_type).strip().lower(),
                "class_label": class_label,
                "event_subtype": subtype,
                "depth_suspicious": depth_suspicious,
                "magnitude_type_nonstandard": str(mag_type) not in {"Mw", "Mww", "Mwb", "ML"},
                "catalog_pull_date": pull,
                "query_hash": source_tag,
                "source": source_tag,
            }
        )
        if max_events is not None and len(rows) >= max_events:
            break

    df = pd.DataFrame(rows)
    log.info(
        "curated_metadata_mapped",
        dataset=dataset_name,
        n_kept=len(df),
        n_explosions=int((df["class_label"] == "explosion").sum()) if not df.empty else 0,
    )
    return df


def _import_seisbench() -> Any:
    """Import seisbench.data lazily, with an actionable error if it's missing."""
    try:
        import seisbench.data as sbd  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "seisbench is required for curated datasets. Install the optional "
            "extra: `uv sync --extra curated` (or `--all-extras`)."
        ) from exc
    return sbd


class SeisBenchLoader:
    """Load configured SeisBench datasets into the seismoforensics catalog schema.

    Args:
        config: The ``curated_datasets`` section of ``configs/data.yaml``.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.enabled: bool = config.get("enabled", False)
        self.datasets: list[dict[str, Any]] = config.get("datasets", [])
        self.explosion_max_depth_km: float = config.get("explosion_max_depth_km", 20.0)
        # Where SeisBench downloads HDF5 waveforms + metadata. Default keeps the
        # data inside the project (config `cache_dir`) instead of ~/.seisbench.
        self.cache_dir: str | None = config.get("cache_dir")

    def load(self) -> pd.DataFrame:
        """Load every configured dataset and return one concatenated catalog.

        Returns:
            Catalog DataFrame (``CatalogEntry`` columns + ``source``), or an
            empty frame if curated loading is disabled or nothing is configured.
        """
        if not self.enabled or not self.datasets:
            log.info("curated_load_skipped", enabled=self.enabled, n=len(self.datasets))
            return pd.DataFrame()

        # Redirect SeisBench's download cache into the project so all curated
        # data lives under `cache_dir` rather than the global ~/.seisbench.
        # SeisBench resolves cache_data_root = SEISBENCH_CACHE_ROOT/"datasets"
        # AT IMPORT TIME, so the env var must be set BEFORE importing seisbench.
        if self.cache_dir:
            import os  # noqa: PLC0415
            from pathlib import Path  # noqa: PLC0415

            cache_root = Path(self.cache_dir).resolve()
            (cache_root / "datasets").mkdir(parents=True, exist_ok=True)
            os.environ["SEISBENCH_CACHE_ROOT"] = str(cache_root)
            log.info("seisbench_cache_root_set", cache_root=str(cache_root))

        sbd = _import_seisbench()
        frames: list[pd.DataFrame] = []
        for spec in self.datasets:
            name = spec["name"]
            try:
                dataset_cls = getattr(sbd, name)
            except AttributeError:
                log.warning("curated_dataset_unknown", dataset=name)
                continue
            ds = dataset_cls()  # downloads/caches on first use
            df = metadata_to_catalog_df(
                ds.metadata,
                dataset_name=name,
                label_map=spec.get("label_map", {"earthquake": "earthquake"}),
                explosion_max_depth_km=self.explosion_max_depth_km,
                max_events=spec.get("max_events"),
            )
            if not df.empty:
                frames.append(df)

        if not frames:
            return pd.DataFrame()
        combined = pd.concat(frames, ignore_index=True)
        log.info(
            "curated_load_complete",
            n_total=len(combined),
            n_explosions=int((combined["class_label"] == "explosion").sum()),
            sources=sorted(combined["source"].unique().tolist()),
        )
        return combined
