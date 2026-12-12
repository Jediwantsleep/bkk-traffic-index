# bkk-traffic-index

**Bangkok Traffic Activity Index from public CCTV stills — with a quantified error budget.**

Turns ~60,000 still images from 100 Bangkok (BMA) traffic cameras into a point-in-time traffic activity index, in the spirit of the UK ONS traffic-camera "busyness" indicator, and measures how much the computer-vision counts can be trusted under different lighting, weather and traffic conditions.

> 🚧 Work in progress — see [`PLAN.md`](PLAN.md) for the roadmap.

## Why

Alternative data (satellite car counts, foot traffic, camera feeds) is only useful when you know how noisy and biased it is. This project builds the full pipeline a statistics agency or a fund would build — ingestion, data-quality flags, detection, calibration against hand labels, index construction — and reports the error alongside every number.

## Pipeline

```
raw images ─► bronze (inventory) ─► silver (quality flags, day/night, detections)
           ─► gold (counts → hourly → index) ─► dashboard
                         ▲
      hand-labelled sample ─► error budget / calibration
      scraped context: weather, Traffy Fondue, BEM traffic, OSM POIs
```

## Data

- Source: Bangkok Metropolitan Administration (BMA) traffic camera images collected for 2110403 DSDE (Chulalongkorn University), ~7 days, 100 cameras.
- **Images are not included in this repository** (privacy: people and licence plates; size). Place them in `data/raw/` or set `BKK_DATA_DIR`.

## Setup

```bash
uv sync            # or: pip install -e .
```

## Run

```bash
python flows/pipeline.py                      # Prefect flow: ingest → quality → gold → DuckDB → checks
python flows/pipeline.py --detect --device 0  # also run YOLO on the GPU (only cameras not done yet)
pytest -q                                     # synthetic tests for silver → gold
```

- Every step is idempotent and incremental; gold is rebuilt from silver with DuckDB SQL in seconds, so changing a confidence threshold in `config/pipeline.toml` needs no re-detection.
- `data/bkk_traffic.duckdb` holds views over all bronze/silver/gold parquet files (`gold_index_city_hourly`, …).
- Automated data-quality checks write `reports/pipeline_checks.md`; any error-level check fails the flow.
- Windows: keep the virtualenv path short (or enable long paths) — Prefect's migration files exceed `MAX_PATH` under a long path.

## Status

| Phase | Status |
|---|---|
| 0. Repo setup | ✅ |
| 1. Data exploration | ✅ |
| 2. Pipeline (gold, DuckDB, Prefect, checks) | ✅ |
| 3. Detection (pilot done, full run pending) | 🚧 |
| 4–8. See PLAN.md | ⬜ |

## References

- ONS, *Using traffic camera images to derive an indicator of busyness* (2020)
- Chen et al., *Estimating Vehicle and Pedestrian Activity from Town and City Traffic Cameras*, Sensors 21(13), 2021
- Statistics Canada, *Traffic volume estimation from traffic camera imagery* (2022)
