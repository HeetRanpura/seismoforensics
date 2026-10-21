"""
Cross-source catalog de-duplication for seismoforensics.

The same physical event is reported by multiple catalogs — a single mining blast
may appear in USGS ComCat, the ISC bulletin, the IASPEI GT list, and the curated
PNW dataset, each with its own ``event_id``. The catalog fetcher's
``drop_duplicates(subset=["event_id"])`` cannot catch these because the ids
differ across providers.

This module merges by **space-time proximity** instead: two rows are the same
event if their origin times are within ``dt_s`` seconds AND their epicenters are
within ``dist_km`` kilometers. Each cluster of duplicates collapses to one
canonical row, chosen by a source-authority ranking (ground-truth locations beat
routine bulletins beat curated re-releases). Provenance is preserved: the
canonical row records every source and event id that fed it.

Why authority order matters: the label and location we keep should come from the
most trustworthy catalog. IASPEI GT events have locations known to ≤5 km; ISC is
the authoritative global bulletin; ComCat is routine; curated datasets are
convenient re-releases of ComCat-derived labels.

Usage::

    from seismoforensics.data.merge import merge_catalogs

    combined = pd.concat([comcat_df, isc_df, pnw_df], ignore_index=True)
    unified = merge_catalogs(combined)
    # unified has one row per physical event, plus `merged_sources` /
    # `merged_event_ids` columns listing everything that was collapsed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

# Default source-authority order, highest trust first. A row's source is matched
# by prefix, so "seisbench:PNW" matches the "seisbench" entry.
DEFAULT_AUTHORITY: tuple[str, ...] = ("iaspei_gt", "isc", "comcat", "seisbench")

_EARTH_RADIUS_KM = 6371.0088


def _authority_rank(source: str, authority: tuple[str, ...]) -> int:
    """Rank a source by trust (lower = more authoritative).

    Matched by prefix so provenance tags like ``seisbench:PNW`` resolve to the
    ``seisbench`` bucket. Unknown sources sort last.
    """
    src = str(source).lower()
    for i, name in enumerate(authority):
        if src.startswith(name):
            return i
    return len(authority)


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    """Great-circle distance (km) from a vector of points to one point."""
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat = lat1r - lat2r
    dlon = lon1r - lon2r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    return np.asarray(2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


class _UnionFind:
    """Minimal disjoint-set for clustering duplicate rows."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def merge_catalogs(
    df: pd.DataFrame,
    dt_s: float = 10.0,
    dist_km: float = 15.0,
    authority: tuple[str, ...] = DEFAULT_AUTHORITY,
) -> pd.DataFrame:
    """Collapse cross-source duplicate events into canonical rows.

    Args:
        df: Concatenated catalog with at least ``event_id``, ``origin_time_utc``,
            ``latitude``, ``longitude``, ``source`` columns.
        dt_s: Max origin-time difference (seconds) for two rows to be the same
            event.
        dist_km: Max epicentral distance (km) for two rows to be the same event.
        authority: Source-authority order (highest trust first); the canonical
            row of each cluster is the one from the most authoritative source.

    Returns:
        One row per physical event. Adds ``merged_sources`` (sorted unique source
        tags) and ``merged_event_ids`` (``source/event_id`` per contributor). The
        canonical row's own fields (location, magnitude, label) come from the
        winning source; original rows are otherwise discarded.

    Raises:
        ValueError: If a required column is missing.
    """
    required = {"event_id", "origin_time_utc", "latitude", "longitude", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"merge_catalogs: missing required columns: {sorted(missing)}")

    if df.empty:
        out = df.copy()
        out["merged_sources"] = pd.Series(dtype=object)
        out["merged_event_ids"] = pd.Series(dtype=object)
        return out

    work = df.reset_index(drop=True).copy()
    # Sort by time so a forward sweep only needs to look at a small window.
    work["_t"] = pd.to_datetime(work["origin_time_utc"], utc=True)
    order = work.sort_values("_t").index.to_numpy()
    times = work.loc[order, "_t"].to_numpy()
    lats = work.loc[order, "latitude"].to_numpy(dtype=float)
    lons = work.loc[order, "longitude"].to_numpy(dtype=float)

    dt_ns = np.timedelta64(int(dt_s * 1e9), "ns")
    uf = _UnionFind(len(order))

    j = 0
    for i in range(len(order)):
        # Advance the left edge of the time window.
        while times[i] - times[j] > dt_ns:
            j += 1
        if i == j:
            continue
        # Candidates are positions j..i-1; keep those also within dist_km.
        # NB: union on SORTED POSITIONS, not on order[...] (original DataFrame
        # indices). `find` below is called with positions, so mixing the two
        # index spaces silently links the wrong rows.
        cand = slice(j, i)
        dists = _haversine_km(lats[cand], lons[cand], lats[i], lons[i])
        for offset, d in enumerate(dists):
            if d <= dist_km:
                uf.union(j + offset, i)

    # Group original-row indices by cluster root.
    clusters: dict[int, list[int]] = {}
    for pos, idx in enumerate(order):
        clusters.setdefault(uf.find(pos), []).append(int(idx))

    canonical_rows: list[pd.Series] = []
    for members in clusters.values():
        sub = work.loc[members]
        ranks = sub["source"].map(lambda s: _authority_rank(s, authority))
        # Winner: most authoritative source; tie-break on a present magnitude.
        has_mag = (
            sub["magnitude"].notna() if "magnitude" in sub else pd.Series(True, index=sub.index)
        )
        winner_idx = (
            sub.assign(_rank=ranks.to_numpy(), _has_mag=has_mag.to_numpy())
            .sort_values(["_rank", "_has_mag"], ascending=[True, False])
            .index[0]
        )

        row = work.loc[winner_idx].copy()
        row["merged_sources"] = sorted(sub["source"].astype(str).unique().tolist())
        row["merged_event_ids"] = [
            f"{s}/{e}" for s, e in zip(sub["source"], sub["event_id"], strict=False)
        ]
        canonical_rows.append(row)

    out = pd.DataFrame(canonical_rows).drop(columns=["_t"]).reset_index(drop=True)
    n_before, n_after = len(work), len(out)
    log.info(
        "catalogs_merged",
        n_before=n_before,
        n_after=n_after,
        n_duplicates_removed=n_before - n_after,
        n_explosions=(
            int((out["class_label"] == "explosion").sum()) if "class_label" in out.columns else None
        ),
    )
    return out
