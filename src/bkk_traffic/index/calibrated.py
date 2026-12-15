"""ระยะ 5: ดัชนีที่ปรับด้วยตัวคูณ k จาก error budget (gold → gold)

อ่าน  gold/image_counts.parquet (จาก index/gold.py) + config/calibration.toml (จาก calibrate/evaluate.py)
เขียน gold/ (สร้างใหม่ทั้งหมดทุกครั้ง → idempotent):

  hourly_cal.parquet          1 แถว/กล้อง/วัน/ชั่วโมง: mean_4wheel (ดิบ) และ mean_4wheel_cal (คูณ k ตามแสงของแต่ละภาพ)
  index_cal_hourly.parquet    I[k,t] = 100 × c_cal[k,t] / b_cal[k,h]  (ค่าฐานจากวันอ้างอิงเท่านั้น)
  index_city_hourly_cal.parquet   ดัชนีเมืองรายชั่วโมง = 100 × Σc / Σb ของกล้องที่ใช้ได้ทั้งสองช่วง (matched)
                              + reportable = จำนวนกล้อง >= min_city_cameras
  index_city_daily.parquet    ดัชนีเมืองรายวัน (Σc/Σb ของคู่ กล้อง×ชั่วโมง ที่ใช้ได้) + 95% CI bootstrap สุ่มกล้อง

ทำไมแยกจาก gold.py: gold.py เป็นการนับ (ไม่มีสมมติฐานเรื่อง error) ส่วนไฟล์นี้ใส่ผลของระยะ 4 (k)
ถ้าติดป้ายเพิ่มแล้ว k เปลี่ยน รันแค่ไฟล์นี้ใหม่ ไม่ต้องสร้าง gold ใหม่

หมายเหตุ: k คูณทั้ง c และ b → ในดัชนี (อัตราส่วน) k หักล้างกันเกือบหมด เหลือผลแค่ชั่วโมงที่แสงต่างกันระหว่างวัน
(เช่น 18:xx ฝนตกฟ้ามืดเร็ว) · k สำคัญกับ "ระดับ" (คัน/ภาพ) เช่น เทียบกลางวันกับกลางคืน หรือรูปร่างโปรไฟล์ 24 ชม.

    python -m bkk_traffic.index.calibrated
"""
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic import config
from bkk_traffic.paths import CONFIG, GOLD

PHASES = ("day", "twilight", "night")


def load_k(path: Path = CONFIG / "calibration.toml") -> pd.DataFrame:
    """ตาราง k ต่อแสง (phase, k, ci_lo, ci_hi, n_images)"""
    with open(path, "rb") as f:
        cal = tomllib.load(f)
    rows = [{"phase": ph, **v} for ph, v in cal["factor_4wheel"].items()]
    return pd.DataFrame(rows).set_index("phase")


def apply_k(images: pd.DataFrame, k: pd.Series | dict) -> pd.Series:
    """จำนวนรถ 4 ล้อหลังปรับ = n_4wheel × k[แสงของภาพนั้น] (NULL คงเป็น NULL)"""
    k = pd.Series(k, dtype=float)
    missing = set(images["phase"].dropna().unique()) - set(k.index)
    if missing:
        raise ValueError(f"calibration.toml ไม่มี k ของแสง: {sorted(missing)}")
    return images["n_4wheel"] * images["phase"].map(k).astype(float)


def hourly(images: pd.DataFrame, k, cfg: dict, with_phase: bool = True) -> pd.DataFrame:
    """ค่าเฉลี่ยต่อภาพรายกล้อง/วัน/ชั่วโมง (ตารางเต็ม) · ใช้เฉพาะภาพที่ตรวจแล้ว (n_4wheel ไม่ NULL)
    with_phase=False ข้ามคอลัมน์ phase (ช้า) ใช้ตอนจำลองซ้ำหลายรอบ"""
    sch = cfg["schedule"]
    img = images.assign(n_4wheel_cal=apply_k(images, k))
    img = img[img["n_4wheel"].notna() & img["hour"].between(sch["first_hour"], sch["last_hour"])]
    g = img.groupby(["camera_id", "date", "hour"])
    agg = g.agg(n_detected=("n_4wheel", "size"), mean_4wheel=("n_4wheel", "mean"),
                mean_4wheel_raw=("n_4wheel_raw", "mean"), mean_4wheel_cal=("n_4wheel_cal", "mean"))
    if with_phase:
        agg["phase"] = g["phase"].agg(lambda s: s.mode().iloc[0])
    grid = pd.MultiIndex.from_product([sorted(images["camera_id"].unique()), sorted(images["date"].unique()),
                                       range(sch["first_hour"], sch["last_hour"] + 1)],
                                      names=["camera_id", "date", "hour"])
    out = agg.reindex(grid).reset_index()
    out["n_detected"] = out["n_detected"].fillna(0).astype(int)
    return out


def baseline(h: pd.DataFrame, cfg: dict, col: str = "mean_4wheel_cal", ref_dates=None) -> pd.DataFrame:
    """b[k,h] = มัธยฐานของ col ในวันอ้างอิงเท่านั้น (point-in-time) · ต้องมี >= min_ref_days วัน"""
    ix = cfg["index"]
    ref = pd.to_datetime(pd.Index(ref_dates or ix["reference_dates"])).date
    r = h[h["date"].isin(ref) & (h["n_detected"] >= ix["min_images_hour"])]
    b = r.groupby(["camera_id", "hour"]).agg(b=(col, "median"), n_ref_days=(col, "size"), max_ref_date=("date", "max"))
    return b[b["n_ref_days"] >= ix["min_ref_days"]].reset_index()


def index_hourly(h: pd.DataFrame, cfg: dict, col: str = "mean_4wheel_cal", ref_dates=None) -> pd.DataFrame:
    """ดัชนีรายกล้องรายชั่วโมง + ธง valid (ชั่วโมงนั้นใช้ได้ทั้งค่าฐานและค่าปัจจุบัน)"""
    ix = cfg["index"]
    ref = pd.to_datetime(pd.Index(ref_dates or ix["reference_dates"])).date
    b = baseline(h, cfg, col, ref_dates)
    out = h.merge(b, on=["camera_id", "hour"], how="left")
    out["in_reference"] = out["date"].isin(ref)
    out["valid"] = (out["n_detected"] >= ix["min_images_hour"]) & (out["b"] >= ix["min_baseline"])
    out["c"] = out[col]
    out["idx"] = np.where(out["valid"], 100 * out["c"] / out["b"], np.nan)
    return out


def city_hourly(ixh: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """ดัชนีเมืองรายชั่วโมง = 100 × Σc / Σb ของกล้องที่ valid ชั่วโมงนั้น (matched sample)"""
    v = ixh[ixh["valid"]]
    g = v.groupby(["date", "hour"]).agg(n_cameras=("idx", "size"), sum_c=("c", "sum"), sum_b=("b", "sum"),
                                       idx_median=("idx", "median"), in_reference=("in_reference", "first"))
    g["idx"] = 100 * g["sum_c"] / g["sum_b"]
    g["reportable"] = g["n_cameras"] >= cfg["index"]["min_city_cameras"]
    return g.reset_index()


def _daily_cam(ixh: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    """Σc, Σb ต่อ กล้อง×วัน (เฉพาะชั่วโมงที่ valid) · กล้อง-วันที่ valid < min_hours ชั่วโมงตัดทิ้ง"""
    v = ixh[ixh["valid"]]
    d = v.groupby(["camera_id", "date"]).agg(sum_c=("c", "sum"), sum_b=("b", "sum"), n_hours=("c", "size"))
    return d[d["n_hours"] >= min_hours].reset_index()


def city_daily(ixh: pd.DataFrame, cfg: dict, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """ดัชนีเมืองรายวัน = 100 × ΣΣc / ΣΣb + 95% CI แบบ cluster bootstrap (สุ่มกล้องแบบใส่คืน)

    สุ่มกล้อง ไม่ใช่สุ่มชั่วโมง เพราะชั่วโมงในกล้องเดียวกันขึ้นลงพร้อมกัน (ไม่อิสระ)
    """
    ix = cfg["index"]
    d = _daily_cam(ixh, ix["min_hours_day"])
    c = d.pivot(index="camera_id", columns="date", values="sum_c")
    b = d.pivot(index="camera_id", columns="date", values="sum_b")
    C, B = c.fillna(0).to_numpy(), b.fillna(0).to_numpy()
    est = 100 * C.sum(0) / B.sum(0)
    ref = pd.to_datetime(pd.Index(ix["reference_dates"])).date
    out = pd.DataFrame({"date": c.columns, "n_cameras": c.notna().sum(0).to_numpy(), "idx": est})
    if n_boot == 0:  # ใช้ตอนจำลองซ้ำ ไม่ต้องการ CI
        return out
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(C), size=(n_boot, len(C)))
    boot = 100 * C[pick].sum(1) / B[pick].sum(1)            # (n_boot, n_dates)
    out["ci_lo"], out["ci_hi"] = np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)
    out["in_reference"] = out["date"].isin(ref)
    out["reportable"] = out["n_cameras"] >= ix["min_city_cameras"]
    out["weekday"] = pd.to_datetime(out["date"]).dt.day_name().str[:3]
    return out


def build(images: pd.DataFrame, cfg: dict, k) -> dict[str, pd.DataFrame]:
    h = hourly(images, k, cfg)
    ixh = index_hourly(h, cfg)
    return {"hourly_cal": h,
            "index_cal_hourly": ixh.rename(columns={"b": "b_cal", "idx": "idx_cal"}).drop(columns="c"),
            "index_city_hourly_cal": city_hourly(ixh, cfg),
            "index_city_daily": city_daily(ixh, cfg)}


def load_images(gold: Path = GOLD) -> pd.DataFrame:
    df = pd.read_parquet(gold / "image_counts.parquet",
                         columns=["camera_id", "file", "ts", "date", "hour", "phase", "n_4wheel", "n_4wheel_raw"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["n_4wheel"] = df["n_4wheel"].astype("float")
    df["n_4wheel_raw"] = df["n_4wheel_raw"].astype("float")
    return df


def run(cfg: dict | None = None, gold: Path = GOLD, calib: Path = CONFIG / "calibration.toml") -> dict:
    cfg = cfg or config.load()
    kt = load_k(calib)
    tables = build(load_images(gold), cfg, kt["k"])
    stats = {"k": kt["k"].round(4).to_dict()}
    for name, df in tables.items():
        out = gold / f"{name}.parquet"
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(out)
        stats[name] = len(df)
    (gold / "_build_calibrated.json").write_text(json.dumps(stats, default=str, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(run())
