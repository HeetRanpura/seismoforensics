"""CLI: Add ISC explosion labels for geographic diversity.

USGS ComCat labels explosions almost exclusively in the United States, so the
global ComCat pass added only ~1,600 non-US blasts. The ISC bulletin is the fix:
it carries "known mine / chemical / nuclear explosion" flags worldwide, and in
mining-dense regions explosions outnumber earthquakes by an order of magnitude.

Two ISC quirks drive the design here:

* ISC's FDSN service rejects the ``eventtype`` parameter, so the fetch runs with
  ``client_side_eventtype_filter`` and filters on the parsed type instead.
* ISC is slow and rate-sensitive, so queries are issued region by region and
  chunked in time, both to stay under the row cap and to keep each request small.

Regions are chosen for explosion density rather than seismicity: mining and
quarrying districts across Europe, Africa, Asia, Australia and South America.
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

WANTED_TYPES = [
    "explosion",
    "quarry blast",
    "mining explosion",
    "chemical explosion",
    "nuclear explosion",
    "experimental explosion",
    "known mine explosion",
    "known chemical explosion",
    "known nuclear explosion",
    "industrial explosion",
]

# Mining / quarrying districts, named so the coverage is auditable.
EXPLOSION_REGIONS: list[dict[str, Any]] = [
    {
        "name": "Fennoscandia",
        "minlatitude": 55,
        "maxlatitude": 71,
        "minlongitude": 4,
        "maxlongitude": 32,
    },
    {
        "name": "Central Europe",
        "minlatitude": 45,
        "maxlatitude": 56,
        "minlongitude": 5,
        "maxlongitude": 30,
    },
    {
        "name": "British Isles",
        "minlatitude": 49,
        "maxlatitude": 61,
        "minlongitude": -11,
        "maxlongitude": 3,
    },
    {
        "name": "Iberia/WMed",
        "minlatitude": 35,
        "maxlatitude": 45,
        "minlongitude": -10,
        "maxlongitude": 5,
    },
    {
        "name": "W Russia/Urals",
        "minlatitude": 45,
        "maxlatitude": 68,
        "minlongitude": 32,
        "maxlongitude": 70,
    },
    {
        "name": "Southern Africa",
        "minlatitude": -35,
        "maxlatitude": -20,
        "minlongitude": 15,
        "maxlongitude": 34,
    },
    {
        "name": "Australia",
        "minlatitude": -40,
        "maxlatitude": -10,
        "minlongitude": 112,
        "maxlongitude": 155,
    },
    {
        "name": "Andes (Cu)",
        "minlatitude": -35,
        "maxlatitude": -5,
        "minlongitude": -76,
        "maxlongitude": -62,
    },
    {
        "name": "E Asia",
        "minlatitude": 20,
        "maxlatitude": 50,
        "minlongitude": 100,
        "maxlongitude": 135,
    },
    {"name": "India", "minlatitude": 8, "maxlatitude": 35, "minlongitude": 68, "maxlongitude": 90},
]


def _time_chunks(start: str, end: str, years: int) -> list[tuple[str, str]]:
    """Split ``[start, end]`` into windows of roughly ``years`` length."""
    t0 = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
    t1 = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    out: list[tuple[str, str]] = []
    cur = t0
    while cur < t1:
        nxt = min(cur + timedelta(days=365 * years), t1)
        out.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt
    return out


@click.command()
@click.option("--config", "-c", default="configs/data.yaml", show_default=True)
@click.option("--minmag", default=2.0, show_default=True, help="Magnitude floor.")
@click.option("--chunk-years", default=2, show_default=True, help="Time-window size per query.")
@click.option(
    "--max-mb",
    default=1024.0,
    show_default=True,
    help="Abort before the catalog directory would exceed this many MB.",
)
@click.option("--regions", default=None, help="Comma-separated region names (default: all).")
def main(config: str, minmag: float, chunk_years: int, max_mb: float, regions: str | None) -> None:
    """Fetch ISC explosion labels across mining districts worldwide."""
    with open(config) as f:
        cfg = yaml.safe_load(f)
    catalog_cfg = cfg["catalog"]
    out_dir = Path(catalog_cfg.get("output_dir", "data/catalogs"))

    base = {
        k: catalog_cfg[k]
        for k in (
            "starttime",
            "endtime",
            "maxmagnitude",
            "max_retries",
            "retry_backoff_base",
            "explosion_max_depth_km",
            "preferred_magnitude_types",
            "collapse_explosion_subtypes",
            "fdsn_limit",
        )
        if k in catalog_cfg
    }

    selected = EXPLOSION_REGIONS
    if regions:
        want = {r.strip().lower() for r in regions.split(",")}
        selected = [r for r in EXPLOSION_REGIONS if r["name"].lower() in want]

    chunks = _time_chunks(base["starttime"], base["endtime"], chunk_years)
    click.echo(
        f"[ISC] {len(selected)} regions x {len(chunks)} chunks "
        f"= {len(selected) * len(chunks)} queries (M>={minmag})"
    )

    frames: list[pd.DataFrame] = []
    for i, region in enumerate(selected, 1):
        box = {k: v for k, v in region.items() if k != "name"}
        got = 0
        for c0, c1 in chunks:
            sub = dict(base, **box)
            sub.update(
                client="ISC",
                source="isc",
                minmagnitude=minmag,
                eventtypes=WANTED_TYPES,
                client_side_eventtype_filter=True,
                starttime=c0,
                endtime=c1,
            )
            try:
                df = CatalogFetcher(sub).fetch()
            except Exception as exc:  # ISC is flaky; skip the window, keep going
                log.warning("isc_chunk_failed", region=region["name"], start=c0, error=str(exc))
                continue
            if not df.empty:
                frames.append(df)
                got += len(df)
        click.echo(f"      {i}/{len(selected)} {region['name']:<16} -> {got} explosions")

        # Disk guard: stop before the catalog directory outgrows the cap.
        used_mb = sum(p.stat().st_size for p in out_dir.glob("*")) / 1e6
        if used_mb > max_mb:
            click.echo(f"      STOPPING: catalog dir at {used_mb:.0f} MB exceeds --max-mb {max_mb}")
            break

    if not frames:
        click.echo("[ISC] Nothing fetched.")
        return

    isc = pd.concat(frames, ignore_index=True)
    click.echo(f"[ISC] ISC explosions fetched: {len(isc)}")

    # Fold into the existing global catalog and de-duplicate across sources.
    for existing in sorted(out_dir.glob("catalog_*_global.parquet")):
        prior = pd.read_parquet(existing)
        if not prior.empty:
            frames.append(prior)
            click.echo(f"[ISC] Folded in {existing.name}: {len(prior)} events")

    unified = merge_catalogs(pd.concat(frames, ignore_index=True))
    n_exp = int((unified["class_label"] == "explosion").sum())
    n_eq = int((unified["class_label"] == "earthquake").sum())
    click.echo(f"[ISC] Unified: {len(unified)} events ({n_eq} earthquakes / {n_exp} explosions)")

    stamp = datetime.now(tz=UTC).date().isoformat()
    pq = out_dir / f"catalog_{stamp}_global.parquet"
    unified.to_parquet(pq, index=False)
    unified.to_csv(out_dir / f"catalog_{stamp}_global.csv", index=False)
    size_mb = sum(p.stat().st_size for p in out_dir.glob("*")) / 1e6
    click.echo(f"[ISC] Saved -> {pq}  (catalog dir now {size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
