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

## External data (phase 6)

All fetched for 25–31 Aug 2026 only, cached under `data/external/` (not in git). Terms checked before use:

| Source | Used for | Access | Licence / terms |
|---|---|---|---|
| [Open-Meteo](https://open-meteo.com) historical API, model `ecmwf_ifs` (~9 km) | hourly rain, temperature, cloud at each camera | 1 request, no key (`scrape/weather.py`) | CC BY 4.0, free for non-commercial use (<10k calls/day) — "Weather data by Open-Meteo.com" |
| [Overture Maps](https://overturemaps.org) `places`, `divisions` | POIs within 500 m; district boundaries | public S3 parquet, bbox filter (`scrape/poi.py`, `scrape/districts.py`) | places: CDLA-Permissive-2.0; divisions: ODbL (from OSM) |
| [OpenStreetMap](https://www.openstreetmap.org) via Overpass API | operating rail / BTS / MRT / ARL stations | 1 query (`scrape/poi.py`) | ODbL — © OpenStreetMap contributors |
| [Traffy Fondue](https://publicapi.traffy.in.th) public API (Team Chadchart) | citizen complaints near cameras | ~8 paged requests, no key (`scrape/traffy.py`); `robots.txt` not present (404) | public API; only counts are stored — no text, addresses or photos |

Not used: BEM expressway volumes (monthly, can't be compared with 7 days).

bmatraffic.com (checked 15 Dec 2026, not yet collected): no `robots.txt` (404), no separate terms page. The site notice says the data is published for public information and **may not be used for commercial purposes without permission** (ห้ามมิให้นำไปใช้เพื่อประโยชน์ทางการค้าโดยมิได้รับอนุญาต). This project is non-commercial; collection (`scrape/bmatraffic.py`, one image per camera every 15 min, 2 s between cameras, 06–21 h) is low-rate, keep images local (people, licence plates) and credit สำนักการจราจรและขนส่ง กทม.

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
| 3. Detection (YOLO11m, road ROI, parked-car filter) | ✅ |
| 4. Hand labels + error budget | ✅ |
| 5. Calibrated index + analysis (city, districts) | ✅ |
| 6. External data (weather, POIs, Traffy Fondue) | ✅ |
| 7–8. See PLAN.md | ⬜ |

## References

- ONS, *Using traffic camera images to derive an indicator of busyness* (2020)
- Chen et al., *Estimating Vehicle and Pedestrian Activity from Town and City Traffic Cameras*, Sensors 21(13), 2021
- Statistics Canada, *Traffic volume estimation from traffic camera imagery* (2022)
