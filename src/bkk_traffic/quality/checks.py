"""ระยะ 2: ตรวจคุณภาพข้อมูลอัตโนมัติหลังสร้าง gold → reports/pipeline_checks.md

แต่ละ check มีระดับ
  error  ผิดแน่ (ข้อมูลซ้ำ, look-ahead, ตัวเลขขัดกันเอง) → flow ล้ม
  warn   ต้องดู แต่ไม่หยุด pipeline (ภาพยังตรวจไม่ครบ, กล้องหาย)

    python -m bkk_traffic.quality.checks
"""
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from bkk_traffic import config
from bkk_traffic.config import CLASSES, FOUR_WHEEL
from bkk_traffic.paths import CONFIG, GOLD, RAW, ROOT, SILVER


@dataclass
class Check:
    name: str
    level: str  # error | warn
    passed: bool
    detail: str


class ChecksFailed(RuntimeError):
    pass


def _one(con, sql: str):
    return con.execute(sql).fetchall()[0][0]


def _n_manual(roi_dir: Path) -> int:
    return sum('"source": "manual"' in p.read_text(encoding="utf-8") for p in roi_dir.glob("*.json"))


def run_checks(cfg: dict, silver: Path = SILVER, gold: Path = GOLD, raw: Path = RAW,
               roi_dir: Path = CONFIG / "roi") -> list[Check]:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'Asia/Bangkok'")
    q = lambda p: p.as_posix().replace("'", "''")  # noqa: E731
    con.execute(f"CREATE VIEW quality AS SELECT * FROM read_parquet('{q(silver / 'quality.parquet')}')")
    for t in ("image_counts", "hourly", "baseline", "index_hourly", "index_city_hourly"):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{q(gold / f'{t}.parquet')}')")
    det = silver / "detections" / cfg["detector"]["tag"]
    has_det = any(det.glob("images_camera_*.parquet"))
    if has_det:
        con.execute(f"CREATE VIEW boxes AS SELECT * FROM read_parquet('{q(det)}/boxes_camera_*.parquet', union_by_name=true)")
        con.execute(f"CREATE VIEW det_images AS SELECT * FROM read_parquet('{q(det)}/images_camera_*.parquet', union_by_name=true)")
    out: list[Check] = []

    def add(name, level, passed, detail=""):
        out.append(Check(name, level, bool(passed), detail))

    # --- silver ---
    n_q = _one(con, "SELECT count(*) FROM quality")
    dup = _one(con, "SELECT count(*) - count(DISTINCT (camera_id, file)) FROM quality")
    add("silver: (camera_id, file) ไม่ซ้ำ", "error", dup == 0, f"ซ้ำ {dup} แถว จาก {n_q:,}")
    bad_ts = _one(con, "SELECT count(*) FROM quality WHERE usable AND ts IS NULL")
    add("silver: ภาพที่ใช้ได้มีเวลาครบ", "error", bad_ts == 0, f"{bad_ts} ภาพไม่มีเวลา")
    cams = pd.read_csv(raw / "cctv_info.csv", dtype={"camera_id": str})["camera_id"]
    con.register("cams_df", pd.DataFrame({"camera_id": cams}))
    no_info = [r[0] for r in con.execute(
        "SELECT DISTINCT camera_id FROM quality WHERE camera_id NOT IN (SELECT camera_id FROM cams_df) ORDER BY 1").fetchall()]
    add("silver: ทุกกล้องมีพิกัดใน cctv_info.csv", "warn", not no_info, ", ".join(no_info) or "ครบ")
    usable_pct = _one(con, "SELECT avg(usable::INT) FROM quality")
    add("silver: ภาพใช้ได้ ≥ 95%", "warn", usable_pct >= .95, f"{100 * usable_pct:.1f}%")
    low = con.execute("""
        SELECT camera_id, CAST(date AS VARCHAR), count(*) n FROM quality GROUP BY ALL HAVING n < 45 ORDER BY n
    """).fetchall()
    add("silver: กล้อง-วัน มีภาพ ≥ 45 (ครึ่งหนึ่งของ ~90)", "warn", not low,
        f"{len(low)} กล้อง-วัน เช่น " + ", ".join(f"{c} {d} ({n})" for c, d, n in low[:5]) if low else "ครบ")

    # --- detections ---
    if has_det:
        orphan = _one(con, "SELECT count(*) FROM boxes b ANTI JOIN det_images d USING (camera_id, file)")
        add("detect: ทุกกล่องมาจากภาพที่บันทึกว่าตรวจแล้ว", "error", orphan == 0, f"{orphan} กล่องไม่มีภาพ")
        badconf = _one(con, "SELECT count(*) FROM boxes WHERE conf < 0 OR conf > 1 OR conf IS NULL")
        add("detect: confidence อยู่ใน [0, 1]", "error", badconf == 0, f"{badconf} กล่อง")
        badbox = _one(con, """
            SELECT count(*) FROM boxes b JOIN quality q USING (camera_id, file)
            WHERE b.x2 <= b.x1 OR b.y2 <= b.y1 OR b.x1 < -1 OR b.y1 < -1 OR b.x2 > q.width + 1 OR b.y2 > q.height + 1
        """)
        add("detect: กล่องอยู่ในขอบภาพ และ x2>x1, y2>y1", "error", badbox == 0, f"{badbox} กล่อง")
        unknown = [r[0] for r in con.execute(
            f"SELECT DISTINCT cls FROM boxes WHERE cls NOT IN ({', '.join(repr(c) for c in CLASSES)})").fetchall()]
        add("detect: คลาสอยู่ในชุดที่รู้จัก", "error", not unknown, ", ".join(map(str, unknown)) or "ครบ")
    cover = _one(con, "SELECT avg(detected::INT) FROM image_counts WHERE usable")
    add("detect: ภาพที่ใช้ได้ถูกตรวจครบ 100%", "warn", cover is not None and cover >= 1,
        f"{100 * (cover or 0):.1f}% ({cfg['detector']['tag']})")
    not_usable_det = _one(con, "SELECT count(*) FROM image_counts WHERE detected AND NOT usable")
    add("detect: ไม่มีผลตรวจบนภาพที่ใช้ไม่ได้", "error", not_usable_det == 0, f"{not_usable_det} ภาพ")

    # --- gold ---
    n_ic = _one(con, "SELECT count(*) FROM image_counts")
    add("gold: image_counts มีครบทุกภาพของ silver", "error", n_ic == n_q, f"{n_ic:,} vs {n_q:,}")
    four = " + ".join(f"n_{c}" for c in FOUR_WHEEL)
    neg = _one(con, f"""SELECT count(*) FROM image_counts WHERE {' OR '.join(f'n_{c} < 0' for c in CLASSES)}
                         OR n_4wheel IS DISTINCT FROM {four}""")
    add("gold: จำนวนไม่ติดลบ และ n_4wheel = car+bus+truck", "error", neg == 0, f"{neg} ภาพ")
    null_ok = _one(con, "SELECT count(*) FROM image_counts WHERE (NOT detected AND n_4wheel IS NOT NULL) OR (detected AND n_4wheel IS NULL)")
    add("gold: ภาพที่ยังไม่ตรวจ/ใช้ไม่ได้ เป็น NULL ไม่ใช่ 0", "error", null_ok == 0, f"{null_ok} ภาพ")
    if has_det:
        four_in = ", ".join(f"'{c}'" for c in FOUR_WHEEL)
        mism = _one(con, f"""
            WITH b AS (SELECT camera_id, file, count(*) n FROM boxes JOIN (
                         SELECT cls, min_conf FROM (VALUES {', '.join(f"('{c}', {float(cfg['thresholds'][c])})" for c in CLASSES)}) t(cls, min_conf)
                       ) t USING (cls) WHERE conf >= min_conf AND cls IN ({four_in}) GROUP BY ALL)
            SELECT count(*) FROM image_counts i LEFT JOIN b USING (camera_id, file)
            WHERE i.detected AND coalesce(b.n, 0) <> i.n_4wheel_raw
        """)
        add("gold: n_4wheel_raw ตรงกับกล่องใน silver (นับใหม่อิสระ)", "error", mism == 0, f"{mism} ภาพไม่ตรง")
        split = _one(con, """SELECT count(*) FROM image_counts WHERE detected AND
                              n_4wheel + n_4wheel_parked + n_4wheel_offroi IS DISTINCT FROM n_4wheel_raw""")
        add("gold: รถ 4 ล้อ นับ + จอด + นอก ROI = ทั้งหมด", "error", split == 0, f"{split} ภาพ")
        det_cams = {p.stem.removeprefix("images_camera_") for p in det.glob("images_camera_*.parquet")}
        flt = cfg.get("filters", {})
        if flt.get("drop_parked"):
            miss = sorted(det_cams - {p.stem.removeprefix("parked_camera_") for p in det.glob("parked_camera_*.parquet")})
            add("filters: ทุกกล้องมีผลหารถจอด (detect/parked.py)", "warn", not miss,
                f"ขาด {len(miss)} กล้อง: " + ", ".join(miss[:10]) if miss else "ครบ")
        if flt.get("use_roi"):
            have = {p.stem for p in roi_dir.glob("*.json")}
            miss = sorted(det_cams - have)
            add("filters: ทุกกล้องมี ROI ถนน (config/roi/)", "warn", not miss,
                f"ขาด {len(miss)} กล้อง: " + ", ".join(miss[:10]) if miss else f"ครบ (แก้มือแล้ว {_n_manual(roi_dir)} กล้อง)")
        heavy = con.execute("""
            SELECT camera_id, 1 - sum(n_4wheel) / sum(n_4wheel_raw) cut FROM image_counts WHERE detected
            GROUP BY 1 HAVING sum(n_4wheel_raw) > 0 AND cut > 0.5 ORDER BY cut DESC""").fetchall()
        add("filters: ไม่มีกล้องที่ตัวกรองตัดรถ 4 ล้อเกิน 50%", "warn", not heavy,
            ", ".join(f"{c} ({100 * x:.0f}%)" for c, x in heavy[:10]) or "ครบ")
    sch = cfg["schedule"]
    n_cam = _one(con, "SELECT count(DISTINCT camera_id) FROM quality")
    n_day = _one(con, "SELECT count(DISTINCT CAST(date AS DATE)) FROM quality")
    exp_rows = n_cam * n_day * (sch["last_hour"] - sch["first_hour"] + 1)
    n_h = _one(con, "SELECT count(*) FROM hourly")
    add("gold: hourly เป็นตารางเต็ม กล้อง×วัน×ชั่วโมง", "error", n_h == exp_rows, f"{n_h:,} vs {exp_rows:,}")
    badcov = _one(con, "SELECT count(*) FROM hourly WHERE coverage < 0 OR coverage > 1 OR n_detected > n_usable OR n_usable > n_images")
    add("gold: coverage ใน [0,1] และ ตรวจ ≤ ใช้ได้ ≤ ทั้งหมด", "error", badcov == 0, f"{badcov} แถว")
    many = _one(con, f"SELECT count(*) FROM hourly WHERE n_images > {60 // sch['interval_min'] + 1}")
    add("gold: ไม่มีชั่วโมงที่ภาพมากผิดปกติ", "warn", many == 0, f"{many} แถว")
    zero_hours = _one(con, "SELECT count(*) FROM hourly WHERE n_images = 0")
    add("gold: ชั่วโมงที่ไม่มีภาพเลย (บันทึกไว้)", "warn", zero_hours == 0, f"{zero_hours:,} กล้อง-ชั่วโมง")

    # --- index: point-in-time ---
    ref = cfg["index"]["reference_dates"]
    leak = _one(con, f"SELECT count(*) FROM baseline WHERE max_ref_date > DATE '{max(ref)}'")
    add("index: ค่าฐานใช้เฉพาะวันอ้างอิง (ไม่ look-ahead)", "error", leak == 0, f"{leak} ค่าฐานใช้วันหลัง {max(ref)}")
    fewdays = _one(con, f"SELECT count(*) FROM baseline WHERE n_ref_days < {cfg['index']['min_ref_days']}")
    add("index: ค่าฐานมีวันอ้างอิงพอ", "error", fewdays == 0, f"{fewdays} ช่อง")
    n_base = _one(con, "SELECT count(*) FROM baseline")
    want = n_cam * (sch["last_hour"] - sch["first_hour"] + 1)
    add("index: มีค่าฐานครบทุกกล้อง×ชั่วโมง", "warn", n_base == want, f"{n_base:,} / {want:,}")
    neg_idx = _one(con, "SELECT count(*) FROM index_hourly WHERE idx_4wheel < 0 OR isnan(idx_4wheel) OR isinf(idx_4wheel)")
    add("index: ดัชนีไม่ติดลบ ไม่เป็น NaN/inf", "error", neg_idx == 0, f"{neg_idx} แถว")
    con.close()
    return out


def report(checks: list[Check], cfg: dict) -> str:
    icon = lambda c: "✅" if c.passed else ("❌" if c.level == "error" else "⚠️")  # noqa: E731
    n_err = sum(not c.passed and c.level == "error" for c in checks)
    n_warn = sum(not c.passed and c.level == "warn" for c in checks)
    L = ["# ผลตรวจคุณภาพ pipeline\n",
         f"สร้างอัตโนมัติ · {pd.Timestamp.now(tz='Asia/Bangkok'):%Y-%m-%d %H:%M} · detector `{cfg['detector']['tag']}`\n",
         f"ผ่าน {sum(c.passed for c in checks)}/{len(checks)} · error {n_err} · warn {n_warn}\n",
         "| | ระดับ | check | รายละเอียด |", "|---|---|---|---|"]
    L += [f"| {icon(c)} | {c.level} | {c.name} | {c.detail} |" for c in checks]
    return "\n".join(L) + "\n"


def main(cfg: dict | None = None, out: Path = ROOT / "reports" / "pipeline_checks.md", **kw) -> list[Check]:
    cfg = cfg or config.load()
    checks = run_checks(cfg, **kw)
    out.parent.mkdir(exist_ok=True)
    out.write_text(report(checks, cfg), encoding="utf-8", newline="\n")
    failed = [c for c in checks if not c.passed and c.level == "error"]
    if failed:
        raise ChecksFailed("; ".join(f"{c.name}: {c.detail}" for c in failed))
    return checks


if __name__ == "__main__":
    for c in main():
        print(("OK  " if c.passed else c.level.upper().ljust(4)), c.name, "|", c.detail)
