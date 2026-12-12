# Detector pilot (phase 3)

Sample: 3 cameras (1815, 141, 1071), 26 Aug 2026, 265 usable images (day 202, twilight 24, night 39). CPU timing, 2 cores.

## Speed and box counts (conf >= 0.25)

| config | ms/img (CPU) | car | truck | bus | motorcycle | person | bicycle |
|---|---|---|---|---|---|---|---|
| yolo11n 640 | 69 | 629 | 136 | 33 | 17 | 138 | 7 |
| yolo11s 640 | 176 | 1054 | 202 | 37 | 30 | 178 | 18 |
| **yolo11m 640** | 489 | 1022 | 201 | 47 | **76** | 169 | 19 |
| yolo11s 960 | 437 | 833 | 306 | 52 | 14 | 115 | 15 |
| yolo11m 960 | 1150 | 924 | 365 | 98 | 51 | 91 | 10 |

## Visual check (annotated samples, not committed)

- Cars in day and twilight: good. At night, glare and wet roads cause many misses, especially in the far lane.
- Upscaling to 960 does not help, because the source is 352x288. It pushes car → truck/bus and loses motorcycles.
- SUVs and pickups are often labelled truck. Merge car+truck+bus as "4-wheel" in the index.
- **Motorcycles: the major weakness.** Riders are detected as `person` while the bike is missed. Dense motorcycle queues at intersections (cam 1815) are almost entirely missed. Off-the-shelf COCO cannot count Bangkok motorcycles.

## Decision

- Baseline: **yolo11m, imgsz 640, keep all boxes conf >= 0.05**. Thresholds are chosen later against the hand-labelled set.
- Index v1: use the "4-wheel" count (car+truck+bus) as the main series. Motorcycles are reported separately as experimental: `motorcycle` + `person` boxes on the road.
- Phase 4: hand-label (stratified) and fine-tune YOLO with a motorcycle class. Measure before/after recall per stratum. This is the main improvement story.
