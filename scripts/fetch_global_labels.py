"""CLI: P1 — fetch a globally diversified label set and merge it with existing catalogs.

Two passes, because explosions and earthquakes need different magnitude floors:

1. **Explosions** — rare enough to query worldwide in one box at the full M>=2.0
   floor without tripping the FDSN result cap.
2. **Earthquakes** — far too numerous for a single global query: at M>=2.0 worldwide
   the request would hit ``fdsn_limit`` and silently return only the earliest N
   events, which biases the set toward 2010. Instead this raises the floor and
   splits the globe into boxes so each sub-query stays under the cap.

Everything is then merged with any existing catalog snapshots via
``merge_catalogs``, which collapses the same physical event reported by several
sources into one canonical row.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click
import pandas as pd
import yaml

from seismoforensics.data.catalog import CatalogFetcher
from seismoforensics.data.merge import merge_catalogs
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

EXPLOSION_TYPES = [
    "explosion",
    "quarry blast",
    "mining explosion",
    "chemical explosion",
    "nuclear explosion",
]

# Globe split into 8 boxes (2 latitude bands x 4 longitude quadrants) so each
# earthquake sub-query returns well under the FDSN result cap.
GLOBAL_REGIONS: list[dict[str, float]] = [
    {"minlatitude": lat0, "maxlatitude": lat1, "minlongitude": lon0, "maxlongitude": lon1}
    for lat0, lat1 in [(-90.0, 0.0), (0.0, 90.0)]
    for lon0, lon1 in [(-180.0, -90.0), (-90.0, 0.0), (0.0, 90.0), (90.0, 180.0)]
]

GLOBAL_BOX: dict[str, float] = {
    "minlatitude": -90.0,
    "maxlatitude": 90.0,
    "minlongitude": -180.0,
    "maxlongitude": 180.0,
}


def _time_chunks(start: str, end: str, years: int) -> list[tuple[str, str]]:
    """Split ``[start, end]`` into windows of roughly ``years`` length.

    FDSN caps every response at ``fdsn_limit``. A sub-query that comes back with
    exactly the cap has been silently truncated, and because USGS orders results
    by time *descending* the rows kept are the most recent ones -- which skews the
    sample hard toward the end of the window. Splitting the time range keeps each
    sub-query comfortably under the cap so the sample stays representative.
    """
    t0 = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
    t1 = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    out: list[tuple[str, str]] = []
    cur = t0
    while cur < t1:
        nxt = min(cur + timedelta(days=365 * years), t1)
        out.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt
    return out


def _base_cfg(catalog_cfg: dict[str, Any]) -> dict[str, Any]:
    """Shared query parameters carried over from configs/data.yaml."""
    keep = (
        "starttime",
        "endtime",
        "fdsn_limit",
        "max_retries",
        "retry_backoff_base",
        "explosion_max_depth_km",
        "preferred_magnitude_types",
        "collapse_explosion_subtypes",
        "maxmagnitude",
    )
    return {k: catalog_cfg[k] for k in keep if k in catalog_cfg}


@click.command()
@click.option("--config", "-c", default="configs/data.yaml", show_default=True)
@click.option(
    "--eq-minmag",
    default=4.5,
    show_default=True,
    help="Magnitude floor for the worldwide earthquake pass (keeps sub-queries under the cap).",
)
@click.option(
    "--exp-minmag",
    default=2.0,
    show_default=True,
    help="Magnitude floor for the worldwide explosion pass.",
)
@click.option(
    "--chunk-years",
    default=2,
    show_default=True,
    help="Split the earthquake pass into time windows this many years long, so no "
    "sub-query hits the FDSN row cap (which would bias the sample toward recent events).",
)
@click.option(
    "--merge-existing/--no-merge-existing",
    default=True,
    show_default=True,
    help="Fold in catalog snapshots already in data/catalogs.",
)
def main(
    config: str,
    eq_minmag: float,
    exp_minmag: float,
    chunk_years: int,
    merge_existing: bool,
) -> None:
    """Build a globally diversified labeled event catalog."""
    with open(config) as f:
        cfg = yaml.safe_load(f)
    catalog_cfg = cfg["catalog"]
    out_dir = Path(catalog_cfg.get("output_dir", "data/catalogs"))
    base = _base_cfg(catalog_cfg)

    frames: list[pd.DataFrame] = []

    # --- Pass 1: explosions worldwide, full magnitude range -----------------
    click.echo(f"[P1] Explosions worldwide (M>={exp_minmag}) ...")
    exp_cfg = dict(base, **GLOBAL_BOX)
    exp_cfg.update(
        client="USGS", source="comcat", minmagnitude=exp_minmag, eventtypes=EXPLOSION_TYPES
    )
    exp_df = CatalogFetcher(exp_cfg).fetch()
    if not exp_df.empty:
        frames.append(exp_df)
        click.echo(f"      -> {len(exp_df)} explosions")

    # --- Pass 2: earthquakes worldwide, box by box and chunk by chunk -------
    chunks = _time_chunks(base["starttime"], base["endtime"], chunk_years)
    cap = int(base.get("fdsn_limit", 10000))
    click.echo(
        f"[P1] Earthquakes worldwide (M>={eq_minmag}): {len(GLOBAL_REGIONS)} boxes "
        f"x {len(chunks)} time chunks = {len(GLOBAL_REGIONS) * len(chunks)} queries ..."
    )
    n_capped = 0
    for i, region in enumerate(GLOBAL_REGIONS, 1):
        box_total = 0
        for c0, c1 in chunks:
            eq_cfg = dict(base, **region)
            eq_cfg.update(
                client="USGS",
                source="comcat",
                minmagnitude=eq_minmag,
                eventtypes=["earthquake"],
                starttime=c0,
                endtime=c1,
            )
            df = CatalogFetcher(eq_cfg).fetch()
            if len(df) >= cap:
                n_capped += 1
                log.warning("fdsn_cap_hit", starttime=c0, endtime=c1, n=len(df), **region)
            if not df.empty:
                frames.append(df)
                box_total += len(df)
        click.echo(
            f"      box {i}/{len(GLOBAL_REGIONS)} "
            f"lat[{region['minlatitude']:.0f},{region['maxlatitude']:.0f}] "
            f"lon[{region['minlongitude']:.0f},{region['maxlongitude']:.0f}] -> {box_total}"
        )
    if n_capped:
        click.echo(
            f"      WARNING: {n_capped} sub-queries still hit the {cap}-row cap; "
            f"results are truncated. Re-run with a smaller --chunk-years."
        )

    # --- Fold in what we already have ---------------------------------------
    if merge_existing:
        for existing in sorted(out_dir.glob("catalog_*_unified.parquet")):
            prior = pd.read_parquet(existing)
            if not prior.empty:
                frames.append(prior)
                click.echo(f"[P1] Folded in {existing.name}: {len(prior)} events")

    if not frames:
        log.warning("global_labels_empty")
        click.echo("[P1] Nothing fetched.")
        return

    combined = pd.concat(frames, ignore_index=True)
    unified = merge_catalogs(combined)

    n_exp = int((unified["class_label"] == "explosion").sum())
    n_eq = int((unified["class_label"] == "earthquake").sum())
    click.echo(
        f"[P1] Unified: {len(unified)} events "
        f"({n_eq} earthquakes / {n_exp} explosions), "
        f"{len(combined) - len(unified)} cross-source duplicates removed"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).date().isoformat()
    pq = out_dir / f"catalog_{stamp}_global.parquet"
    csv = out_dir / f"catalog_{stamp}_global.csv"
    unified.to_parquet(pq, index=False)
    unified.to_csv(csv, index=False)
    log.info("global_catalog_saved", path=str(pq), n_rows=len(unified), n_explosions=n_exp)
    click.echo(f"[P1] Saved -> {pq}")
    click.echo(f"[P1] Saved -> {csv}")


if __name__ == "__main__":
    main()
