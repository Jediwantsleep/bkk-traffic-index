"""ระยะ 1: ธงคุณภาพต่อภาพ (silver/quality.parquet) + รายงานคุณภาพข้อมูล (reports/data_quality.md)

ธงต่อภาพ
  corrupt      เปิดภาพไม่ได้ หรือชื่อไฟล์อ่านเวลาไม่ได้
  dup_exact    ไฟล์เหมือนภาพก่อนหน้าของกล้องเดียวกันทุก byte (MD5 ตรงกัน)
  placeholder  ไฟล์เดียวกันทุก byte (MD5) โผล่ใน >= PLACEHOLDER_CAMS กล้อง = ภาพแทนตอนกล้องเสีย
               (ใน dataset นี้คือภาพขาวล้วน 400×266 ~1.4 KB)
  ไม่ใช้ dHash จับ "กล้องค้าง": ตรวจด้วยตาแล้วจับผิด — กล้องที่ฉากนิ่ง ภาพห่าง 10 นาทีมี dHash ต่างกัน 0–2 bit
  ทั้งที่รถเปลี่ยนและนาฬิกาบนภาพเดินแล้ว (mean abs diff 8–12 จาก 255) จึงใช้ MD5 ซ้ำแทน
  และจะเช็กความต่างระดับ pixel อีกครั้งตอนอ่านภาพในระยะ 3
  flat         ภาพแทบเป็นสีเดียว (contrast < FLAT_CONTRAST) เช่น จอดำ/เทา
  usable       ไม่ติดธงข้างบนเลย
ช่วงแสงจากมุมดวงอาทิตย์: day (> 6°), twilight (-6° ถึง 6°), night (< -6°)

    python -m bkk_traffic.quality.report
"""
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.paths import BRONZE, RAW, ROOT, SILVER

PLACEHOLDER_CAMS = 3
FLAT_CONTRAST = 5.0
GAP_MIN = 30


def hamming(a: pd.Series, b: pd.Series) -> pd.Series:
    out = []
    for x, y in zip(a, b):
        out.append(np.nan if not isinstance(x, str) or not isinstance(y, str) else bin(int(x, 16) ^ int(y, 16)).count("1"))
    return pd.Series(out, index=a.index, dtype="float")


def load_inventory() -> pd.DataFrame:
    files = sorted((BRONZE / "inventory").glob("camera_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["camera_id", "ts"]).reset_index(drop=True)


def flag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("camera_id", sort=False)
    df["gap_min"] = g["ts"].diff().dt.total_seconds() / 60
    df["corrupt"] = ~df["ok"] | ~df["name_ok"]
    df["dup_exact"] = df["md5"].eq(g["md5"].shift())
    df["dhash_prev_dist"] = hamming(df["dhash"], g["dhash"].shift())  # เก็บไว้อ้างอิง ไม่ใช้ตัดสิน
    cams_per_md5 = df.groupby("md5")["camera_id"].nunique()
    df["placeholder"] = df["md5"].map(cams_per_md5) >= PLACEHOLDER_CAMS
    df["flat"] = df["contrast"].fillna(0) < FLAT_CONTRAST
    df["usable"] = ~(df["corrupt"] | df["dup_exact"] | df["placeholder"] | df["flat"])
    # กล้องถ่ายเฉพาะ 06:00–21:00 ทุกวัน: ช่องว่างข้ามคืนเป็นเรื่องปกติ นับเฉพาะช่องว่างภายในวันเดียวกัน
    same_day = df["ts"].dt.date.eq(g["ts"].shift().dt.date)
    df["in_window_gap"] = same_day & (df["gap_min"] > GAP_MIN)
    df["phase"] = pd.cut(df["sun_elev"], [-90, -6, 6, 90], labels=["night", "twilight", "day"])
    df["date"] = df["ts"].dt.date
    df["hour"] = df["ts"].dt.hour
    return df


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def report(df: pd.DataFrame, cams: pd.DataFrame) -> str:
    n = len(df)
    ncam = df["camera_id"].nunique()
    per_cam = df.groupby("camera_id").size()
    gaps = df["gap_min"].dropna()
    days = df.groupby("date").size()
    per_cam_day = df.groupby(["camera_id", "date"]).size().unstack(fill_value=0)
    use = df.groupby("camera_id")["usable"].mean().sort_values()
    phase = df.groupby("phase", observed=True).agg(n=("file", "size"), bright=("brightness", "median"),
                                                   usable=("usable", "mean"))
    big_gaps = df[df["in_window_gap"]].sort_values("gap_min", ascending=False)
    first = df.groupby("date")["ts"].min().dt.strftime("%H:%M")
    last = df.groupby("date")["ts"].max().dt.strftime("%H:%M")
    missing_info = sorted(set(df["camera_id"]) - set(cams["camera_id"]))
    res = df.groupby(["width", "height"]).size().sort_values(ascending=False)

    L = []
    L.append("# รายงานคุณภาพข้อมูล (ระยะ 1)\n")
    L.append(f"สร้างจาก `data/bronze/inventory/` · {pd.Timestamp.now(tz='Asia/Bangkok'):%Y-%m-%d %H:%M}\n")
    L.append("## ภาพรวม\n")
    L.append(f"- ภาพทั้งหมด **{n:,}** ภาพ จาก **{ncam}** กล้อง (กล้องละ {per_cam.min()}–{per_cam.max()}, มัธยฐาน {int(per_cam.median())})")
    L.append(f"- ช่วงเวลา: **{df['ts'].min():%Y-%m-%d %H:%M} ถึง {df['ts'].max():%Y-%m-%d %H:%M}** (เวลาจากชื่อไฟล์ ถือเป็นเวลากรุงเทพฯ)")
    L.append(f"- ช่วงห่างระหว่างภาพ (กล้องเดียวกัน): มัธยฐาน **{gaps.median():.1f} นาที**, "
             f"P5 {gaps.quantile(.05):.1f}, P95 {gaps.quantile(.95):.1f}, สูงสุด {gaps.max():.0f} นาที")
    L.append(f"- เวลาที่ถ่ายในแต่ละวัน: {first.min()}–{last.max()} (ไม่มีภาพช่วงกลางคืน 21:00–06:00)")
    L.append(f"- ช่องว่างเกิน {GAP_MIN} นาทีภายในวันเดียวกัน: {len(big_gaps):,} ครั้ง ใน {big_gaps['camera_id'].nunique()} กล้อง")
    L.append(f"- ความละเอียดภาพ: " + ", ".join(f"{int(w)}×{int(h)} ({c:,})" for (w, h), c in res.head(4).items()))
    if missing_info:
        L.append(f"- ⚠️ กล้องที่ไม่มีใน `cctv_info.csv`: {', '.join(missing_info)}")
    L.append("\n## ภาพต่อวัน (ทุกกล้องรวมกัน)\n")
    L.append("| วันที่ | ภาพ | ภาพแรก | ภาพสุดท้าย |\n|---|---|---|---|")
    L += [f"| {d} ({pd.Timestamp(d):%a}) | {c:,} | {first[d]} | {last[d]} |" for d, c in days.items()]
    L.append("\n## ธงคุณภาพ\n")
    L.append("| ธง | ภาพ | % |\n|---|---|---|")
    for col, label in [("corrupt", "เปิดไม่ได้ / ชื่อไฟล์ผิด"), ("dup_exact", "ซ้ำกับภาพก่อนหน้าทุก byte"),
                       ("placeholder", f"ไฟล์เดียวกันใน ≥{PLACEHOLDER_CAMS} กล้อง = ภาพแทนกล้องเสีย"),
                       ("flat", f"ภาพสีเดียว (contrast < {FLAT_CONTRAST:g})"), ("usable", "**ใช้ได้**")]:
        L.append(f"| {label} | {int(df[col].sum()):,} | {pct(df[col].mean())} |")
    fl = df[df["flat"]]
    if len(fl):
        by_hour = fl.groupby("hour").size()
        L.append(f"\nภาพสีเดียวทั้งหมดเป็นภาพขาวล้วน (ภาพแทนตอนกล้องเสีย) พบใน {fl['camera_id'].nunique()} กล้อง "
                 f"กล้องละ {fl.groupby('camera_id').size().min()}–{fl.groupby('camera_id').size().max()} ภาพ · "
                 "แยกตามชั่วโมง: " + ", ".join(f"{h:02d}:00 = {n}" for h, n in by_hour.items()))
        if by_hour.idxmax() in (7, 8):
            L.append("⚠️ ภาพเสียกระจุกในช่วงพีคเช้า ถ้าตัดทิ้งเฉย ๆ ดัชนีช่วงเช้าจะมีข้อมูลน้อยลง ต้องเติมหรือถ่วงน้ำหนักในระยะ 5")
    L.append("\n## ช่วงแสง (จากมุมดวงอาทิตย์ที่พิกัดกล้อง)\n")
    L.append("| ช่วง | ภาพ | ความสว่างมัธยฐาน (0–255) | ใช้ได้ |\n|---|---|---|---|")
    L += [f"| {p} | {int(r.n):,} | {r.bright:.0f} | {pct(r.usable)} |" for p, r in phase.iterrows()]
    L.append("\n## กล้องที่ใช้ได้น้อยที่สุด 10 ตัว\n")
    L.append("| กล้อง | ภาพ | ใช้ได้ |\n|---|---|---|")
    L += [f"| {c} | {per_cam[c]} | {pct(u)} |" for c, u in use.head(10).items()]
    L.append(f"\nกล้องที่ใช้ได้ ≥ 95%: {int((use >= .95).sum())} ตัว · < 80%: {int((use < .8).sum())} ตัว\n")
    L.append("## ช่องว่างยาวที่สุดภายในวัน 10 ครั้ง\n")
    L.append("| กล้อง | ขาดก่อนภาพเวลา | นาที |\n|---|---|---|")
    L += [f"| {r.camera_id} | {r.ts:%m-%d %H:%M} | {r.gap_min:.0f} |" for r in big_gaps.head(10).itertuples()]
    L.append("\n## ภาพต่อกล้องต่อวัน (สรุป)\n")
    L.append(f"- กล้อง-วัน ที่ไม่มีภาพเลย: {int((per_cam_day == 0).sum().sum())} จาก {per_cam_day.size}")
    L.append(f"- ภาพต่อกล้องต่อวัน มัธยฐาน {int(np.median(per_cam_day.values))}, ต่ำสุด {int(per_cam_day.values.min())}, สูงสุด {int(per_cam_day.values.max())}")
    return "\n".join(L) + "\n"


def main() -> None:
    cams = pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
    df = flag(load_inventory())
    SILVER.mkdir(parents=True, exist_ok=True)
    keep = ["camera_id", "file", "ts", "date", "hour", "phase", "sun_elev", "gap_min", "brightness", "contrast",
            "dark_frac", "width", "height", "md5", "dhash", "dhash_prev_dist",
            "corrupt", "dup_exact", "placeholder", "flat", "usable", "in_window_gap"]
    df[keep].to_parquet(SILVER / "quality.parquet", index=False)
    out = ROOT / "reports" / "data_quality.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report(df, cams), encoding="utf-8", newline="\n")
    print(f"wrote {SILVER / 'quality.parquet'} ({len(df):,} rows) and {out}")


if __name__ == "__main__":
    main()
