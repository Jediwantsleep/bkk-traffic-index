"""ระยะ 2: silver → gold ด้วย DuckDB SQL

อ่าน  silver/quality.parquet + silver/detections/<tag>/{images,boxes}_camera_*.parquet
เขียน gold/ (parquet ทั้งหมด สร้างใหม่ทุกครั้งจาก silver → idempotent, ~วินาทีเดียว):

  image_counts.parquet   1 แถว/ภาพ (ทุกภาพ รวมภาพเสีย) นับกล่องต่อคลาสที่ conf >= threshold
                         ภาพที่ยังไม่ได้ตรวจ / ใช้ไม่ได้ → จำนวนเป็น NULL (ไม่ใช่ 0)
                         เพราะภาพเสียกระจุกช่วงพีคเช้า ถ้านับเป็น 0 ดัชนีเช้าจะต่ำผิด
  hourly.parquet         1 แถว/กล้อง/วัน/ชั่วโมง (ตารางเต็ม ชั่วโมงที่ไม่มีภาพเลยก็มีแถว)
                         ค่าเฉลี่ยต่อภาพ (ไม่ใช่ผลรวม) จึงเทียบกันได้แม้ภาพหายบางช่อง + coverage
  baseline.parquet       ค่าฐาน b[k,h] = มัธยฐานของ mean_4wheel ในวันอ้างอิงเท่านั้น (point-in-time)
  index_hourly.parquet   I[k,t] = 100 × c[k,t] / b[k,h]
  index_city_hourly.parquet  รวมทุกกล้องที่มีทั้งค่าฐานและข้อมูลชั่วโมงนั้น (mean, median, จำนวนกล้อง)

ตัวกรองตอนนับ (config [filters]):
  ROI ถนน   นับเฉพาะกล่องที่จุดกลางขอบล่างอยู่ใน config/roi/<id>.json (กล้องที่ไม่มีไฟล์ = นับทั้งภาพ)
  รถจอด     ไม่นับกล่องที่ detect/parked.py ตัดสินว่าจอด (กล้องที่ยังไม่รัน = ไม่ตัด)
  n_4wheel_raw / n_4wheel_parked / n_4wheel_offroi เก็บไว้ดูว่าตัวกรองตัดไปเท่าไร

ยังไม่ได้ทำ (ระยะ 4–5): ตัวคูณปรับจาก error budget, เลือกช่วงอ้างอิงจริง

    python -m bkk_traffic.index.gold
"""
import json
from pathlib import Path

import duckdb
import pandas as pd

from bkk_traffic import config
from bkk_traffic.config import CLASSES, FOUR_WHEEL
from bkk_traffic.detect import roi as roi_mod
from bkk_traffic.paths import CONFIG, GOLD, SILVER

BOX_COLS = "camera_id VARCHAR, file VARCHAR, cls VARCHAR, conf DOUBLE, x1 DOUBLE, y1 DOUBLE, x2 DOUBLE, y2 DOUBLE"


def _glob(p: Path) -> str:
    return p.as_posix().replace("'", "''")


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'Asia/Bangkok'")
    return con


def register_silver(con, cfg: dict, silver: Path = SILVER, roi_dir: Path = CONFIG / "roi") -> int:
    """สร้าง view quality / det_images / boxes / parked / roi_cells / thresholds คืนจำนวนกล้องที่มีผล detection"""
    con.execute(f"CREATE OR REPLACE VIEW quality AS SELECT * REPLACE (CAST(phase AS VARCHAR) AS phase) "
                f"FROM read_parquet('{_glob(silver / 'quality.parquet')}')")
    det = silver / "detections" / cfg["detector"]["tag"]
    n_cam = len(list(det.glob("images_camera_*.parquet")))
    if n_cam:
        con.execute(f"CREATE OR REPLACE VIEW det_images AS SELECT camera_id::VARCHAR AS camera_id, file "
                    f"FROM read_parquet('{_glob(det)}/images_camera_*.parquet', union_by_name=true)")
        # ไฟล์ boxes ของกล้องที่ไม่เจออะไรเลยมีคอลัมน์ชนิด null → cast ให้ตรงทุกคอลัมน์
        # box_idx = ลำดับแถวในไฟล์ของกล้อง (ตรงกับ detect/parked.py)
        con.execute(f"CREATE OR REPLACE VIEW boxes AS SELECT camera_id::VARCHAR camera_id, file::VARCHAR file, "
                    f"cls::VARCHAR cls, conf::DOUBLE conf, x1::DOUBLE x1, y1::DOUBLE y1, x2::DOUBLE x2, y2::DOUBLE y2, "
                    f"file_row_number::BIGINT box_idx "
                    f"FROM read_parquet('{_glob(det)}/boxes_camera_*.parquet', union_by_name=true, file_row_number=true)")
    else:  # ยังไม่ได้รัน YOLO: gold ยังสร้างได้ (จำนวนเป็น NULL ทั้งหมด) เพื่อให้ flow ทดสอบได้ตั้งแต่ต้นจนจบ
        con.execute("CREATE OR REPLACE VIEW det_images AS SELECT NULL::VARCHAR camera_id, NULL::VARCHAR file WHERE false")
        con.execute(f"CREATE OR REPLACE TABLE boxes ({BOX_COLS}, box_idx BIGINT)")
    flt = cfg.get("filters", {})
    if n_cam and flt.get("drop_parked", False) and any(det.glob("parked_camera_*.parquet")):
        con.execute(f"CREATE OR REPLACE VIEW parked AS SELECT camera_id::VARCHAR camera_id, box_idx::BIGINT box_idx, "
                    f"parked::BOOLEAN parked FROM read_parquet('{_glob(det)}/parked_camera_*.parquet', union_by_name=true)")
    else:
        con.execute("CREATE OR REPLACE TABLE parked (camera_id VARCHAR, box_idx BIGINT, parked BOOLEAN)")
    cells = roi_mod.cells_table(int(flt.get("roi_cell", 4)), roi_dir if flt.get("use_roi", False) else None)
    con.register("roi_df", cells)
    con.execute("CREATE OR REPLACE TABLE roi_cells AS SELECT camera_id::VARCHAR camera_id, cx, cy FROM roi_df")
    con.execute("CREATE OR REPLACE TABLE roi_cams AS SELECT DISTINCT camera_id FROM roi_cells")
    thr = pd.DataFrame({"cls": list(CLASSES), "min_conf": [float(cfg["thresholds"][c]) for c in CLASSES]})
    con.register("thr_df", thr)
    con.execute("CREATE OR REPLACE TABLE thresholds AS SELECT * FROM thr_df")
    return n_cam


def build_tables(con, cfg: dict) -> None:
    sch, ix = cfg["schedule"], cfg["index"]
    per_hour = 60 // sch["interval_min"]
    ref = ", ".join(f"DATE '{d}'" for d in ix["reference_dates"])
    n_cls = ",\n      ".join(f"count(*) FILTER (WHERE b.cls = '{c}') AS n_{c}" for c in CLASSES)
    img_cls = ",\n      ".join(f"CASE WHEN d.file IS NOT NULL THEN coalesce(c.n_{c}, 0) END AS n_{c}" for c in CLASSES)
    four = " + ".join(f"n_{c}" for c in FOUR_WHEEL)
    mean_cls = ",\n      ".join(f"avg(n_{c}) AS mean_{c}" for c in (*CLASSES, "4wheel", "4wheel_raw"))

    cell = int(cfg.get("filters", {}).get("roi_cell", 4))
    four_in = ", ".join(f"'{c}'" for c in FOUR_WHEEL)
    # ทุกกล่องที่ผ่าน threshold + ธง parked / in_roi
    con.execute(f"""
    CREATE OR REPLACE TABLE boxes_flagged AS
    SELECT b.camera_id, b.file, b.cls, b.box_idx,
      coalesce(p.parked, false) AS parked,
      (rc.camera_id IS NULL OR c.camera_id IS NOT NULL) AS in_roi
    FROM boxes b
    JOIN thresholds t ON b.cls = t.cls AND b.conf >= t.min_conf
    LEFT JOIN parked p ON p.camera_id = b.camera_id AND p.box_idx = b.box_idx
    LEFT JOIN roi_cams rc ON rc.camera_id = b.camera_id
    LEFT JOIN roi_cells c ON c.camera_id = b.camera_id
      AND c.cx = floor((b.x1 + b.x2) / 2 / {cell})::INT AND c.cy = floor(greatest(b.y2 - 0.5, 0) / {cell})::INT
    """)
    con.execute(f"""
    CREATE OR REPLACE TABLE image_counts AS
    WITH counts AS (
      SELECT b.camera_id, b.file,
      {n_cls.replace("WHERE b.cls", "WHERE b.in_roi AND NOT b.parked AND b.cls")},
      count(*) FILTER (WHERE b.cls IN ({four_in})) AS n_4wheel_raw,
      count(*) FILTER (WHERE b.cls IN ({four_in}) AND b.parked) AS n_4wheel_parked,
      count(*) FILTER (WHERE b.cls IN ({four_in}) AND NOT b.parked AND NOT b.in_roi) AS n_4wheel_offroi
      FROM boxes_flagged b
      GROUP BY ALL
    )
    SELECT q.camera_id, q.file, q.ts, CAST(q.date AS DATE) AS date, q.hour, q.phase, q.sun_elev, q.usable,
      d.file IS NOT NULL AS detected,
      {img_cls},
      {", ".join(f"CASE WHEN d.file IS NOT NULL THEN coalesce(c.{k}, 0) END AS {k}" for k in ("n_4wheel_raw", "n_4wheel_parked", "n_4wheel_offroi"))}
    FROM quality q
    LEFT JOIN det_images d ON d.camera_id = q.camera_id AND d.file = q.file
    LEFT JOIN counts c ON c.camera_id = q.camera_id AND c.file = q.file
    """)
    con.execute(f"ALTER TABLE image_counts ADD COLUMN n_4wheel INTEGER")
    con.execute(f"UPDATE image_counts SET n_4wheel = {four}")

    con.execute(f"""
    CREATE OR REPLACE TABLE hourly AS
    WITH grid AS (
      SELECT c.camera_id, d.date, h.hour
      FROM (SELECT DISTINCT camera_id FROM image_counts) c,
           (SELECT DISTINCT date FROM image_counts) d,
           range({sch['first_hour']}, {sch['last_hour'] + 1}) h(hour)
    ), agg AS (
      SELECT camera_id, date, hour,
        count(*) AS n_images,
        count(*) FILTER (WHERE usable) AS n_usable,
        count(*) FILTER (WHERE detected) AS n_detected,
        mode(phase) AS phase,
      {mean_cls}
      FROM image_counts GROUP BY ALL
    )
    SELECT g.camera_id, g.date, g.hour,
      coalesce(a.n_images, 0) AS n_images, coalesce(a.n_usable, 0) AS n_usable,
      coalesce(a.n_detected, 0) AS n_detected,
      least(coalesce(a.n_detected, 0) / {per_hour}.0, 1.0) AS coverage,
      a.* EXCLUDE (camera_id, date, hour, n_images, n_usable, n_detected)
    FROM grid g LEFT JOIN agg a USING (camera_id, date, hour)
    ORDER BY ALL
    """)

    # ค่าฐาน: ใช้เฉพาะวันอ้างอิง (point-in-time) และชั่วโมงที่ตรวจได้พอ
    con.execute(f"""
    CREATE OR REPLACE TABLE baseline AS
    SELECT camera_id, hour,
      median(mean_4wheel) AS b_4wheel,
      count(*) AS n_ref_days,
      max(date) AS max_ref_date
    FROM hourly
    WHERE date IN ({ref}) AND n_detected >= {ix['min_images_hour']}
    GROUP BY ALL
    HAVING count(*) >= {ix['min_ref_days']}
    """)

    con.execute(f"""
    CREATE OR REPLACE TABLE index_hourly AS
    SELECT h.camera_id, h.date, h.hour, h.phase, h.n_detected, h.coverage, h.mean_4wheel,
      b.b_4wheel, b.n_ref_days,
      h.date IN ({ref}) AS in_reference,
      CASE WHEN h.n_detected >= {ix['min_images_hour']} AND b.b_4wheel >= {ix['min_baseline']}
           THEN 100 * h.mean_4wheel / b.b_4wheel END AS idx_4wheel
    FROM hourly h LEFT JOIN baseline b USING (camera_id, hour)
    ORDER BY ALL
    """)

    con.execute("""
    CREATE OR REPLACE TABLE index_city_hourly AS
    SELECT date, hour, any_value(in_reference) AS in_reference,
      count(idx_4wheel) AS n_cameras,
      avg(idx_4wheel) AS idx_mean, median(idx_4wheel) AS idx_median,
      stddev_samp(idx_4wheel) / sqrt(count(idx_4wheel)) AS idx_se_naive
    FROM index_hourly
    GROUP BY ALL
    ORDER BY ALL
    """)


GOLD_TABLES = ("image_counts", "hourly", "baseline", "index_hourly", "index_city_hourly")


def run(cfg: dict | None = None, silver: Path = SILVER, gold: Path = GOLD, roi_dir: Path = CONFIG / "roi") -> dict:
    cfg = cfg or config.load()
    gold.mkdir(parents=True, exist_ok=True)
    con = connect()
    n_cam = register_silver(con, cfg, silver, roi_dir)
    build_tables(con, cfg)
    stats = {"detector": cfg["detector"]["tag"], "cameras_detected": n_cam,
             "cameras_roi": con.execute("SELECT count(*) FROM roi_cams").fetchall()[0][0],
             "cameras_parked": con.execute("SELECT count(DISTINCT camera_id) FROM parked").fetchall()[0][0]}
    for t in GOLD_TABLES:
        out = gold / f"{t}.parquet"
        tmp = out.with_suffix(".tmp")
        con.execute(f"COPY {t} TO '{_glob(tmp)}' (FORMAT parquet)")
        tmp.replace(out)  # เขียนเสร็จค่อยแทนที่ กันไฟล์ครึ่ง ๆ
        stats[t] = con.execute(f"SELECT count(*) FROM {t}").fetchall()[0][0]
    (gold / "_build.json").write_text(json.dumps({**stats, "config": cfg}, default=str, indent=2), encoding="utf-8")
    con.close()
    return stats


if __name__ == "__main__":
    print(run())
