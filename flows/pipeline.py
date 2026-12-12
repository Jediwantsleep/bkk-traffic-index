"""Prefect flow ของทั้ง pipeline: ingest → quality → detect → gold → duckdb → checks

ทุกขั้น idempotent + incremental
  ingest  ข้ามกล้องที่จำนวนไฟล์เท่าเดิม (ภาพใหม่ → ทำเฉพาะกล้องนั้น)
  quality คำนวณธงใหม่ทั้งหมดจาก bronze (61k แถว ไม่กี่วินาที; ธง placeholder ต้องดูข้ามกล้อง)
  detect  ข้ามกล้องที่ตรวจครบแล้ว · ปิดไว้เป็นค่าเริ่มต้น (ช้า ควรรันบน GPU) เปิดด้วย --detect
  gold    สร้างใหม่ทั้งหมดจาก silver ด้วย DuckDB (เปลี่ยน threshold ใน config แล้วรันใหม่ได้ทันที)
  checks  ตรวจคุณภาพ → reports/pipeline_checks.md · มี error = flow ล้ม

    python flows/pipeline.py                      # ไม่รัน YOLO ใช้ผล detection ที่มีอยู่
    python flows/pipeline.py --detect --device 0  # รัน YOLO บนการ์ดจอด้วย (เฉพาะกล้องที่ยังไม่ได้ทำ)
    python flows/pipeline.py --skip-ingest        # ข้ามการอ่านภาพ (bronze มีแล้ว)

ไม่ต้องเปิด Prefect server: Prefect 3 เปิด server ชั่วคราวให้เอง ถ้าอยากดู UI ให้รัน `prefect server start` ก่อน
"""
import argparse

from prefect import flow, get_run_logger, task

from bkk_traffic import config, db
from bkk_traffic.index import gold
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


@task(name="gold: counts → hourly → index")
def gold_task(cfg: dict) -> dict:
    return gold.run(cfg)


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
    stats = gold_task(cfg)
    log.info(f"gold: {stats}")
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
