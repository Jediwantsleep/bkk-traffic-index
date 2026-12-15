"""ระยะ 7: ย่อ gold → ตารางเล็กสำหรับ dashboard (app/snapshot/)

dashboard อ่านเฉพาะโฟลเดอร์นี้ (ไม่แตะ data/ หรือภาพ CCTV) → deploy ขึ้น Streamlit Cloud ได้โดยไม่ต้องมี data/
ทุกตารางเป็นตัวเลขรวม (ไม่มีภาพ ไม่มีป้ายทะเบียน) ขนาดรวม < 1 MB

    python -m bkk_traffic.index.snapshot          # อ่าน data/gold + data/external + config → เขียน app/snapshot/

ต้องรันหลัง index/calibrated.py (และ scrape/districts.py, scrape/weather.py ถ้ามี)
"""
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic import config
from bkk_traffic.index import analysis as an
from bkk_traffic.index import calibrated as cal
from bkk_traffic.paths import CONFIG, DATA, GOLD, RAW, ROOT

OUT = ROOT / "app" / "snapshot"
EXT = DATA / "external"
MIN_DISTRICT_CAMS = 5   # รายงานเขต/กลุ่มเขตที่มีกล้อง ≥ 5 ตัว (เหมือนระยะ 5)
K_CLUSTERS = 3


def _ixh(gold: Path) -> pd.DataFrame:
    ix = pd.read_parquet(gold / "index_cal_hourly.parquet")
    ix["camera_id"] = ix["camera_id"].astype(str)
    ix["date"] = pd.to_datetime(ix["date"]).dt.date
    return ix.rename(columns={"mean_4wheel_cal": "c", "b_cal": "b", "idx_cal": "idx"})


def cameras(cfg: dict, ixh: pd.DataFrame, gold: Path) -> pd.DataFrame:
    """1 แถว/กล้อง: ชื่อ พิกัด เขต กลุ่มโปรไฟล์ ระดับ คัน/ภาพ อัตราส่วนเสาร์อาทิตย์"""
    info = pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
    out = info[["camera_id", "location", "location_detail", "location_en", "latitude", "longitude"]].copy()
    out["dist_center_km"] = an.haversine_km(out["latitude"], out["longitude"]).round(2)
    if (EXT / "bkk_districts.geojson").exists():
        from bkk_traffic.scrape import districts
        out = out.merge(districts.assign(info)[["camera_id", "district_en", "district_th", "zone"]], on="camera_id")
    h = pd.read_parquet(gold / "hourly_cal.parquet").assign(camera_id=lambda d: d["camera_id"].astype(str),
                                                            date=lambda d: d["date"].astype(str))
    prof = an.camera_profiles(h, cfg)
    _, labels = an.cluster_profiles(prof, ks=[K_CLUSTERS])
    per, _ = an.weekend_effect(ixh.assign(date=lambda d: d["date"].astype(str)))
    out = out.set_index("camera_id")
    ok = h[h["n_detected"] >= cfg["index"]["min_images_hour"]]
    out["level"] = ok.groupby("camera_id")["mean_4wheel_cal"].mean().round(2)
    out["cluster"] = labels[K_CLUSTERS]
    out["we_ratio"] = per.set_index("camera_id")["ratio"].round(3)
    out["we_sig_bh"] = per.set_index("camera_id")["sig_bh"]
    return out.reset_index()


def profiles(cfg: dict, gold: Path, cams: pd.DataFrame) -> pd.DataFrame:
    """โปรไฟล์ 15 ชม. เฉลี่ยของแต่ละกลุ่ม (รูปร่าง, 1.0 = ระดับปกติของกล้อง)"""
    h = pd.read_parquet(gold / "hourly_cal.parquet").assign(camera_id=lambda d: d["camera_id"].astype(str),
                                                            date=lambda d: d["date"].astype(str))
    prof = an.camera_profiles(h, cfg).stack().rename("shape").reset_index()
    prof = prof.merge(cams[["camera_id", "cluster"]], on="camera_id").dropna(subset=["cluster"])
    g = prof.groupby(["cluster", "hour"])["shape"].agg(["mean", "size"]).reset_index()
    return g.rename(columns={"mean": "shape", "size": "n_cameras"})


def group_daily(cfg: dict, ixh: pd.DataFrame, cams: pd.DataFrame) -> pd.DataFrame:
    """ดัชนีรายวัน + CI ต่อเขต (≥5 กล้อง) และกลุ่มเขต (≥5 กล้อง)"""
    if "district_en" not in cams:
        return pd.DataFrame()
    out = []
    for level, col in (("district", "district_en"), ("zone", "zone")):
        n = cams.groupby(col)["camera_id"].size()
        keep = n[n >= MIN_DISTRICT_CAMS].index
        groups = cams[cams[col].isin(keep)].set_index("camera_id")[col]
        z = an.zone_daily(ixh, cfg, groups)
        out.append(z.assign(level=level))
    z = pd.concat(out, ignore_index=True)
    th = cams.drop_duplicates("district_en").set_index("district_en")["district_th"]
    z["name_th"] = np.where(z["level"] == "district", z["group"].map(th), z["group"])
    return z


def district_shapes(cams: pd.DataFrame, tol: float = 0.0008) -> dict | None:
    """ขอบเขตเขต (ย่อจุดให้ไฟล์เล็ก) เฉพาะเขตที่มีกล้อง"""
    p = EXT / "bkk_districts.geojson"
    if not p.exists():
        return None
    import shapely
    fc = json.loads(p.read_text(encoding="utf-8"))
    n = cams.groupby("district_en")["camera_id"].size()
    feats = []
    for f in fc["features"]:
        name = f["properties"]["district_en"]
        if name not in n.index:
            continue
        g = shapely.simplify(shapely.from_geojson(json.dumps(f["geometry"])), tol, preserve_topology=True)
        g = shapely.set_precision(g, 1e-5)
        feats.append({"type": "Feature", "geometry": json.loads(shapely.to_geojson(g)),
                      "properties": {**f["properties"], "n_cameras": int(n[name])}})
    return {"type": "FeatureCollection", "features": feats}


def rain_daily(cams: pd.DataFrame) -> pd.DataFrame:
    """ฝนเฉลี่ยข้ามกล้อง (มม./ชม.) รายวัน รายชั่วโมง ช่วง 06–20 น. (Open-Meteo)"""
    p = EXT / "weather_hourly.csv"
    if not p.exists():
        return pd.DataFrame()
    w = pd.read_csv(p, dtype={"camera_id": str, "date": str})
    w = w[w["camera_id"].isin(cams["camera_id"]) & w["hour"].between(6, 20)]
    return w.groupby(["date", "hour"])["precip_mm"].mean().round(3).reset_index()


def coverage(gold: Path) -> pd.DataFrame:
    """กล้อง × วัน: ภาพทั้งหมด / ใช้ได้ / ตรวจแล้ว (คุณภาพข้อมูล)"""
    im = pd.read_parquet(gold / "image_counts.parquet", columns=["camera_id", "date", "usable", "detected"])
    im["camera_id"] = im["camera_id"].astype(str)
    return im.groupby(["camera_id", "date"]).agg(n_images=("usable", "size"), n_usable=("usable", "sum"),
                                                 n_detected=("detected", "sum")).reset_index()


def error_budget() -> dict:
    with open(CONFIG / "calibration.toml", "rb") as f:
        k = tomllib.load(f)
    return {"threshold_4wheel": k["threshold_4wheel"],
            "k": {ph: v for ph, v in k["factor_4wheel"].items()},
            # ชุดทดสอบ (เปิดครั้งที่ 2, ป้าย v2) จาก reports/error_budget.md
            "test": {"bias_after_k": 1.02, "ci_lo": 0.92, "ci_hi": 1.13, "n_images": 120},
            "labels": {"n_images": 274, "n_tune": 154, "n_test": 120}}


def build(gold: Path = GOLD, out: Path = OUT) -> dict:
    cfg = config.load()
    out.mkdir(parents=True, exist_ok=True)
    ixh = _ixh(gold)
    cams = cameras(cfg, ixh, gold)
    keep = ["camera_id", "date", "hour", "phase", "n_detected", "c", "b", "idx", "valid", "in_reference"]
    hourly = ixh[keep].copy()
    for c_ in ("c", "b", "idx"):
        hourly[c_] = hourly[c_].astype("float32").round(3)
    hourly["date"] = hourly["date"].astype(str)
    tables = {
        "cameras": cams,
        "camera_hourly": hourly,
        "city_daily": pd.read_parquet(gold / "index_city_daily.parquet").assign(date=lambda d: d["date"].astype(str)),
        "city_hourly": pd.read_parquet(gold / "index_city_hourly_cal.parquet").assign(date=lambda d: d["date"].astype(str)),
        "group_daily": group_daily(cfg, ixh, cams).assign(date=lambda d: d["date"].astype(str)),
        "cluster_profiles": profiles(cfg, gold, cams),
        "rain_hourly": rain_daily(cams),
        "coverage": coverage(gold).assign(date=lambda d: d["date"].astype(str)),
    }
    sizes = {}
    for name, df in tables.items():
        if df.empty:
            continue
        p = out / f"{name}.parquet"
        df.to_parquet(p, index=False)
        sizes[name] = p.stat().st_size
    shapes = district_shapes(cams)
    if shapes:
        (out / "districts.geojson").write_text(json.dumps(shapes, ensure_ascii=False), encoding="utf-8")
        sizes["districts.geojson"] = (out / "districts.geojson").stat().st_size
    meta = {"error_budget": error_budget(), "reference_dates": cfg["index"]["reference_dates"],
            "min_city_cameras": cfg["index"]["min_city_cameras"], "min_district_cameras": MIN_DISTRICT_CAMS,
            "source": "gold built from 61,319 CCTV stills, 100 cameras, 25-31 Aug 2026 (06:00-21:00, every 10 min)"}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return sizes


if __name__ == "__main__":
    for k, v in build().items():
        print(f"{k:20s} {v / 1024:7.1f} KB")
