"""ระยะ 4: สุ่มภาพมาติดป้ายมือ → labels/sample_v1.csv (อยู่ใน git, มีแค่ชื่อไฟล์ ไม่มีภาพ)

แบ่งกลุ่ม (strata) = กล้อง × แสง (day / twilight / night) × ความหนาแน่น (ต่ำ / สูง)
  - ความหนาแน่น = จำนวนรถ 4 ล้อที่ YOLO เจอ (n_4wheel_raw, ก่อนตัด ROI/รถจอด) เทียบกับมัธยฐานของกล้อง×แสงนั้น
    ใช้ผลของ YOLO แบ่งกลุ่มได้ ไม่ทำให้ผลเอียง เพราะทุกภาพมี "น้ำหนัก" = จำนวนภาพทั้งหมดในกลุ่ม / จำนวนที่สุ่มได้
  - สุ่มกลุ่มละ 1 ภาพ → กล้องละ 6 ภาพ × 100 กล้อง ≈ 600 ภาพ
  - กลางคืน/พลบค่ำมีภาพน้อย (~24%) แต่ได้ 2/3 ของตัวอย่าง (oversample) เพราะ detector พลาดมากตอนมืด
    ตอนสรุปผลรวมทั้งเมืองใช้ weight ถ่วงกลับ

แบ่งชุดตาม "กล้อง" (ไม่ใช่ตามภาพ): 60% ของกล้อง = ชุดจูน (tune), 40% = ชุดทดสอบ (test)
  ถ้าแบ่งตามภาพ กล้องเดียวกันจะอยู่ทั้งสองชุด → ผลทดสอบดีเกินจริง (กล้องมีมุม/ระยะเฉพาะตัว)
  ห้ามดูผลชุดทดสอบจนกว่าจะจูนเสร็จ (evaluate.py --final)

order = ลำดับที่ติดป้าย (สุ่ม) → ติดไปครึ่งเดียวก็ยังเป็นตัวอย่างที่กระจายทุกกลุ่ม

    python -m bkk_traffic.calibrate.sample            # ไม่ทับไฟล์เดิม
    python -m bkk_traffic.calibrate.sample --force    # สุ่มใหม่ (ป้ายที่ติดไปแล้วจะไม่ตรงกับตัวอย่าง!)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.paths import GOLD, LABELS, SILVER

SAMPLE = LABELS / "sample_v1.csv"
SEED = 20261214
TUNE_FRAC = 0.6


def population(silver: Path = SILVER, gold: Path = GOLD) -> pd.DataFrame:
    """ภาพที่ใช้ได้และ YOLO ตรวจแล้ว + กลุ่มความหนาแน่น"""
    q = pd.read_parquet(silver / "quality.parquet",
                        columns=["camera_id", "file", "date", "hour", "phase", "usable", "width", "height"])
    q["phase"] = q["phase"].astype(str)
    c = pd.read_parquet(gold / "image_counts.parquet", columns=["camera_id", "file", "detected", "n_4wheel_raw"])
    df = q[q["usable"]].merge(c[c["detected"]], on=["camera_id", "file"])
    med = df.groupby(["camera_id", "phase"])["n_4wheel_raw"].transform("median")
    df["density"] = np.where(df["n_4wheel_raw"] > med, "high", "low")
    return df.drop(columns=["usable", "detected"])


def draw(pop: pd.DataFrame, seed: int = SEED, tune_frac: float = TUNE_FRAC) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (cam, phase), g in pop.groupby(["camera_id", "phase"], sort=True):
        halves = {k: h for k, h in g.groupby("density")}
        # ปกติกลุ่มละ 1 ภาพ · ถ้าครึ่งสูงว่าง (เช่นรถ 0 คันทุกภาพ) เอา 2 ภาพจากครึ่งต่ำ
        plan = [("low", 1), ("high", 1)] if len(halves) == 2 else [(next(iter(halves)), 2)]
        used_dates = set()
        for dens, k in plan:
            h = halves[dens]
            # เลี่ยงวันซ้ำในกล้อง×แสงเดียวกัน ถ้าทำได้
            cand = h[~h["date"].astype(str).isin(used_dates)]
            cand = cand if len(cand) >= k else h
            pick = cand.iloc[rng.choice(len(cand), size=k, replace=False)]
            used_dates |= set(pick["date"].astype(str))
            for _, r in pick.iterrows():
                rows.append(r.to_dict() | {"stratum_n": len(h), "stratum_k": k})
    s = pd.DataFrame(rows)
    s["weight"] = s["stratum_n"] / s["stratum_k"]   # ภาพนี้ "เป็นตัวแทน" กี่ภาพในประชากร
    cams = np.array(sorted(s["camera_id"].unique()))
    rng.shuffle(cams)
    tune = set(cams[: round(tune_frac * len(cams))])
    s["split"] = np.where(s["camera_id"].isin(tune), "tune", "test")
    s["order"] = rng.permutation(len(s)) + 1
    cols = ["order", "camera_id", "file", "date", "hour", "phase", "density", "n_4wheel_raw",
            "split", "weight", "stratum_n", "width", "height"]
    return s[cols].sort_values("order").reset_index(drop=True)


def build(force: bool = False, out: Path = SAMPLE) -> pd.DataFrame:
    if out.exists() and not force:
        return pd.read_csv(out, dtype={"camera_id": str})
    s = draw(population())
    out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(out, index=False, lineterminator="\n")
    return s


def load(path: Path = SAMPLE) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"camera_id": str})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    s = build(a.force)
    print(f"{SAMPLE}: {len(s)} ภาพ, {s['camera_id'].nunique()} กล้อง")
    print(s.pivot_table(index="phase", columns="split", values="file", aggfunc="count"))
