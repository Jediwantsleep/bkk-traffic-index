"""Prefect flow ของทั้ง pipeline: ingest → quality → detect → parked → roi → gold → calibrated → duckdb → checks

ทุกขั้น idempotent + incremental
  ingest  ข้ามกล้องที่จำนวนไฟล์เท่าเดิม (ภาพใหม่ → ทำเฉพาะกล้องนั้น)
  quality คำนวณธงใหม่ทั้งหมดจาก bronze (61k แถว ไม่กี่วินาที; ธง placeholder ต้องดูข้ามกล้อง)
  detect  ข้ามกล้องที่ตรวจครบแล้ว · ปิดไว้เป็นค่าเริ่มต้น (ช้า ควรรันบน GPU) เปิดด้วย --detect
  parked  หารถจอด (อ่านภาพ) ข้ามกล้องที่ทำแล้วและ config [parked] ไม่เปลี่ยน
  roi     ร่าง ROI อัตโนมัติเฉพาะกล้องที่ยังไม่มีไฟล์ config/roi/<id>.json (ไม่ทับที่แก้มือ)
  gold    สร้างใหม่ทั้งหมดจาก silver ด้วย DuckDB (เปลี่ยน threshold ใน config แล้วรันใหม่ได้ทันที)
  calibrated  ดัชนีที่คูณ k จาก config/calibration.toml (ระยะ 5) → gold/*_cal, index_city_daily
  checks  ตรวจคุณภาพ → reports/pipeline_checks.md · มี error = flow ล้ม

    python flows/pipeline.py                      # ไม่รัน YOLO ใช้ผล detection ที่มีอยู่
    python flows/pipeline.py --detect --device 0  # รัน YOLO บนการ์ดจอด้วย (เฉพาะกล้องที่ยังไม่ได้ทำ)
    python flows/pipeline.py --skip-ingest        # ข้ามการอ่านภาพ (bronze มีแล้ว)

ไม่ต้องเปิด Prefect server: Prefect 3 เปิด server ชั่วคราวให้เอง ถ้าอยากดู UI ให้รัน `prefect server start` ก่อน
"""
import argparse

from prefect import flow, get_run_logger, task

from bkk_traffic import config, db
from bkk_traffic.index import calibrated, gold
from bkk_traffic.ingest import inventory
from bkk_traffic.quality import checks, report


@task(name="ingest: inventory → bronze")
def ingest_task(max_seconds: float) -> None:
    inventory.run(max_seconds, None)


@task(name="quality: flags → silver")
def quality_task() -> None:
    report.main()


@task(name="detect: YOLO → silver")
def detect_task(cfg: dict, device: str | None, max_seconds: float) -> None:
    from bkk_traffic.detect import yolo
    model, imgsz = cfg["detector"]["tag"].rsplit("_", 1)
    yolo.run(f"{model}.pt", int(imgsz), 0.05, device, 16, None, None, max_seconds)


@task(name="parked: รถจอด → silver")
def parked_task(cfg: dict, max_seconds: float) -> dict:
    from bkk_traffic.detect import parked
    return parked.run(cfg=cfg, max_seconds=max_seconds)


@task(name="roi: ร่าง ROI กล้องใหม่")
def roi_task(cfg: dict) -> dict:
    from bkk_traffic.detect import roi
    from bkk_traffic.paths import SILVER
    det = SILVER / "detections" / cfg["detector"]["tag"]
    cams = [p.stem.removeprefix("images_camera_") for p in det.glob("images_camera_*.parquet")]
    new = [c for c in cams if roi.load(c) is None]
    return roi.draft(new, cfg=cfg) if new else {}


@task(name="gold: counts → hourly → index")
def gold_task(cfg: dict) -> dict:
    return gold.run(cfg)


@task(name="calibrated: ดัชนีปรับ k")
def calibrated_task(cfg: dict) -> dict:
    return calibrated.run(cfg)


@task(name="duckdb: views")
def duckdb_task(cfg: dict) -> list[str]:
    return db.build(cfg)


@task(name="checks: data quality")
def checks_task(cfg: dict) -> list[str]:
    res = checks.main(cfg)  # error → ChecksFailed → task/flow ล้ม
    return [f"{'OK' if c.passed else c.level.upper()}: {c.name} | {c.detail}" for c in res]


@flow(name="bkk-traffic-pipeline")
def bkk_pipeline(skip_ingest: bool = False, detect: bool = False, device: str | None = None,
                 max_seconds: float = float("inf")) -> dict:
    log = get_run_logger()
    cfg = config.load()
    if not skip_ingest:
        ingest_task(max_seconds)
    quality_task()
    if detect:
        detect_task(cfg, device, max_seconds)
    if cfg.get("filters", {}).get("drop_parked"):
        log.info(f"parked: {len(parked_task(cfg, max_seconds))} cameras updated")
    if cfg.get("filters", {}).get("use_roi"):
        log.info(f"roi drafted: {roi_task(cfg)}")
    stats = gold_task(cfg)
    log.info(f"gold: {stats}")
    log.info(f"calibrated: {calibrated_task(cfg)}")
    log.info(f"duckdb views: {duckdb_task(cfg)}")
    for line in checks_task(cfg):
        (log.info if line.startswith("OK") else log.warning)(line)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    bkk_pipeline(a.skip_ingest, a.detect, a.device, a.max_seconds)
