"""ไฟล์ DuckDB กลาง (data/bkk_traffic.duckdb) — มีแต่ view ชี้ไปที่ parquet ของ bronze/silver/gold

ไม่คัดลอกข้อมูลเข้า DuckDB: parquet เป็นต้นฉบับ ไฟล์ .duckdb เล็กและสร้างใหม่ได้ทุกเมื่อ
ใช้จาก notebook / dashboard:

    import duckdb
    con = duckdb.connect("data/bkk_traffic.duckdb", read_only=True)
    con.sql("SELECT * FROM gold_index_city_hourly").df()

    python -m bkk_traffic.db
"""
from pathlib import Path

import duckdb

from bkk_traffic import config
from bkk_traffic.paths import BRONZE, DATA, GOLD, RAW, SILVER

DB_PATH = DATA / "bkk_traffic.duckdb"


def _q(p: Path) -> str:
    return p.as_posix().replace("'", "''")


def views(cfg: dict) -> dict[str, tuple[Path, str]]:
    """ชื่อ view → (ไฟล์/โฟลเดอร์ที่ต้องมี, SQL)"""
    det = SILVER / "detections" / cfg["detector"]["tag"]
    v = {
        "cameras": (RAW / "cctv_info.csv",
                    f"SELECT * FROM read_csv('{_q(RAW / 'cctv_info.csv')}', types={{'camera_id': 'VARCHAR'}})"),
        "bronze_inventory": (BRONZE / "inventory",
                             f"SELECT * FROM read_parquet('{_q(BRONZE / 'inventory')}/camera_*.parquet', union_by_name=true)"),
        "silver_quality": (SILVER / "quality.parquet", f"SELECT * FROM read_parquet('{_q(SILVER / 'quality.parquet')}')"),
        "silver_det_images": (det, f"SELECT * FROM read_parquet('{_q(det)}/images_camera_*.parquet', union_by_name=true)"),
        "silver_boxes": (det, f"SELECT * EXCLUDE (file_row_number), file_row_number AS box_idx "
                              f"FROM read_parquet('{_q(det)}/boxes_camera_*.parquet', union_by_name=true, file_row_number=true)"),
    }
    if any(det.glob("parked_camera_*.parquet")):
        v["silver_parked"] = (det, f"SELECT * FROM read_parquet('{_q(det)}/parked_camera_*.parquet', union_by_name=true)")
    for t in ("image_counts", "hourly", "baseline", "index_hourly", "index_city_hourly",
              "hourly_cal", "index_cal_hourly", "index_city_hourly_cal", "index_city_daily"):  # ระยะ 5
        v[f"gold_{t}"] = (GOLD / f"{t}.parquet", f"SELECT * FROM read_parquet('{_q(GOLD / f'{t}.parquet')}')")
    return v


def build(cfg: dict | None = None, db_path: Path = DB_PATH) -> list[str]:
    cfg = cfg or config.load()
    con = duckdb.connect(str(db_path))
    con.execute("SET TimeZone = 'Asia/Bangkok'")
    made = []
    for name, (need, sql) in views(cfg).items():
        ok = need.exists() and (need.is_file() or any(need.glob("*.parquet")))
        if ok:
            con.execute(f"CREATE OR REPLACE VIEW {name} AS {sql}")
            made.append(name)
        else:
            con.execute(f"DROP VIEW IF EXISTS {name}")
    con.close()
    return made


if __name__ == "__main__":
    print(f"{DB_PATH}: {build()}")
