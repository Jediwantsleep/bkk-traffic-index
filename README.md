# bkk-traffic-index

**Bangkok Traffic Activity Index from public CCTV stills — with a quantified error budget.**

Turns 61,319 still images from 100 Bangkok (BMA) traffic cameras into a point-in-time traffic activity index, in the spirit of the UK ONS traffic-camera "busyness" indicator, and measures how much the computer-vision counts can be trusted under different lighting and traffic conditions.

▶️ **Video walkthrough (Thai, English subtitles):** https://youtu.be/R9UOlfVX1ws
📊 **Dashboard:** `streamlit run app/streamlit_app.py` (reads only the small aggregated tables in `app/snapshot/`, no images)

## Why

Alternative data (satellite car counts, foot traffic, camera feeds) is only useful when you know how noisy and biased it is. This project builds the full pipeline a statistics agency or a fund would build — ingestion, data-quality flags, detection, calibration against hand labels, index construction — and reports the error alongside every number.

The question is **"can we build and validate the signal?"**, not "can we trade it": with 7 days of data there is no basis for financial or long-run claims.

## Key results

| | |
|---|---|
| Data | 61,319 images, 100 cameras, Tue 25 – Mon 31 Aug 2026 (rainy season), 06:00–21:00 every 10 min |
| Detector | YOLO11m (COCO), 640 px, 4-wheel vehicles at conf ≥ 0.15, road ROI per camera, parked-car filter |
| Hand labels | 274 images (154 tune / 120 held-out test), stratified by light × road × density |
| Count bias on test set | **1.02 [0.92–1.13]** after a per-light correction factor k (day 1.17, night 1.42, twilight 1.41) |
| City index (Tue–Wed = 100) | Thu 94 · Fri 100 · **Sat 82 · Sun 75** · Mon 91 |
| Weekend / weekday | **0.84 [0.81–0.88]** (bootstrap over cameras) |
| Heavy rain | −4.6% [−9.5, +0.4] (day fixed effects) — not significant |
| Land use | cameras near offices / government POIs drop much more at weekends than those near shops (survives Benjamini–Hochberg, controls for distance to centre) |
| Traffy Fondue | flooding complaints +12% per mm of rain in the previous 3 h — confirms the rain data, but unrelated to traffic volume |

Motorcycles are detected far too rarely by an off-the-shelf COCO model (recall 5–12%), so they are **not** included in the index. Full numbers: [`reports/error_budget.md`](reports/error_budget.md), [`reports/data_quality.md`](reports/data_quality.md), [`reports/pipeline_checks.md`](reports/pipeline_checks.md).

## Pipeline

```
raw images ─► bronze (inventory) ─► silver (quality flags, day/night, detections, parked cars)
           ─► gold (counts → hourly → calibrated index, city / district) ─► snapshot ─► dashboard
                         ▲
      hand-labelled sample ─► error budget / calibration factor k
      external context: Open-Meteo weather, Overture/OSM POIs & districts, Traffy Fondue
```

- Every detection box is stored with its confidence, so thresholds can change without re-running YOLO.
- Baselines and normalisation use a fixed reference window (Tue–Wed) only — no look-ahead.
- Uncertainty: bootstrap / cluster SE over cameras; day-level variables have n = 7.
- Pipeline is idempotent and incremental (Prefect flow, DuckDB SQL over parquet).

| Folder | What |
|---|---|
| `src/bkk_traffic/ingest`, `quality` | image inventory, broken / frozen / duplicate images, day-night flags |
| `src/bkk_traffic/detect` | YOLO, road ROI (`config/roi/`), parked-vehicle filter |
| `src/bkk_traffic/calibrate` | labelling tools, threshold choice, k factors, test-set evaluation |
| `src/bkk_traffic/index` | gold tables, calibrated index, analysis, external-data models, dashboard snapshot |
| `src/bkk_traffic/scrape` | weather, POIs, district boundaries, Traffy Fondue |
| `app/` | Streamlit + pydeck dashboard |
| `labels/` | hand labels (points only, no images) |

## Data

- Source: Bangkok Metropolitan Administration traffic cameras (สำนักการจราจรและขนส่ง กทม.), images collected for the course 2110403 DSDE, Chulalongkorn University.
- **Images are not included in this repository** (privacy: people and licence plates; size). Place them in `data/raw/` or set `BKK_DATA_DIR` (see `.env.example`).
- Known gaps: 504 blank images concentrated in the 07:00–09:00 peak, ~07:20–08:50 on 27 Aug missing for 69 cameras, no night-time images (21:00–06:00).

## External data

All fetched for 25–31 Aug 2026 only, cached under `data/external/` (not in git). Terms checked before use:

| Source | Used for | Access | Licence / terms |
|---|---|---|---|
| [Open-Meteo](https://open-meteo.com) historical API, model `ecmwf_ifs` (~9 km) | hourly rain, temperature, cloud at each camera | 1 request, no key (`scrape/weather.py`) | CC BY 4.0 — "Weather data by Open-Meteo.com" |
| [Overture Maps](https://overturemaps.org) `places`, `divisions` | POIs within 500 m; district boundaries | public S3 parquet, bbox filter (`scrape/poi.py`, `scrape/districts.py`) | places: CDLA-Permissive-2.0; divisions: ODbL (from OSM) |
| [OpenStreetMap](https://www.openstreetmap.org) via Overpass API | operating rail / BTS / MRT / ARL stations | 1 query (`scrape/poi.py`) | ODbL — © OpenStreetMap contributors |
| [Traffy Fondue](https://publicapi.traffy.in.th) public API | citizen complaints near cameras | ~8 paged requests, no key (`scrape/traffy.py`); no `robots.txt` | public API; only counts are stored — no text, addresses or photos |

Not used: BEM expressway volumes (monthly, can't be compared with 7 days). `scrape/bmatraffic.py` is an experimental live-image collector that was tried and then discontinued; it is not used in any result.

## Setup and run

```bash
uv sync            # or: pip install -e .

python flows/pipeline.py                      # Prefect flow: ingest → quality → gold → DuckDB → checks
python flows/pipeline.py --detect --device 0  # also run YOLO on the GPU (only cameras not done yet)
python -m bkk_traffic.index.calibrated        # calibrated city / district index
python -m bkk_traffic.index.snapshot          # small tables for the dashboard
streamlit run app/streamlit_app.py
pytest -q                                     # synthetic tests
```

Windows: keep the virtualenv path short (or enable long paths) — Prefect's migration files exceed `MAX_PATH` under a long path.

## Limitations

- 7 days in one rainy-season week: day-level comparisons rest on n = 7, and the reference window choice is the largest source of error in the index.
- Daytime only (06:00–21:00); night and twilight counts need larger correction factors.
- Road ROIs are auto-drafted and not yet hand-checked for every camera.
- Motorcycles excluded (would need fine-tuning on Bangkok images).

## References

- ONS, *Using traffic camera images to derive an indicator of busyness* (2020)
- Chen et al., *Estimating Vehicle and Pedestrian Activity from Town and City Traffic Cameras*, Sensors 21(13), 2021
- Statistics Canada, *Traffic volume estimation from traffic camera imagery* (2022)
