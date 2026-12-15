"""ฝน / อุณหภูมิ / เมฆ รายชั่วโมงที่พิกัดกล้อง จาก Open-Meteo Historical Weather API (ระยะ 6.1)

แหล่งข้อมูล: https://archive-api.open-meteo.com/v1/archive (ฟรี ไม่ต้องมี key, ใช้ได้ทั้งงานไม่เชิงพาณิชย์,
ใบอนุญาต CC BY 4.0 → ต้องให้เครดิต "Weather data by Open-Meteo.com")
  - โมเดล ecmwf_ifs (กริด ~9 กม.) → 100 กล้องตกอยู่ใน 9 ช่องกริด
    (era5 ~25 กม. ได้แค่ 2 ช่อง, era5_land ไม่มีฝนช่วงนี้)
  - ⚠️ เป็นค่าจากโมเดล (reanalysis/analysis) ไม่ใช่เครื่องวัดฝน: ฝนพายุฟ้าคะนองเฉพาะจุดอาจคลาดเวลา/ตำแหน่ง
  - เวลา = เวลากรุงเทพฯ (timezone=Asia/Bangkok) · ค่า precipitation ของชั่วโมง HH:00 = ฝนสะสม "ชั่วโมงก่อนหน้า"
    (HH-1:00 → HH:00) ตามนิยามของ Open-Meteo → join กับชั่วโมงภาพ h ต้องใช้แถวเวลา h+1

เขียน
  data/external/open_meteo_<model>_<start>_<end>.json   (ไฟล์ดิบจาก API, 1 รายการ/กล้อง เรียงตาม camera_id)
  data/external/weather_hourly.csv                      (camera_id, date, hour, precip_mm, temp_c, cloud_pct, cell)
     precip_mm ของแถว (date, hour) = ฝนระหว่าง hour:00–hour+1:00 แล้ว (เลื่อนให้แล้ว)

    python -m bkk_traffic.scrape.weather            # ดาวน์โหลด (ข้ามถ้ามีไฟล์ดิบแล้ว) + สร้าง csv
    python -m bkk_traffic.scrape.weather --force
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from bkk_traffic.paths import DATA, RAW

URL = "https://archive-api.open-meteo.com/v1/archive"
EXT = DATA / "external"
MODEL = "ecmwf_ifs"
START, END = "2026-08-25", "2026-08-31"
VARS = {"precipitation": "precip_mm", "temperature_2m": "temp_c", "cloud_cover": "cloud_pct"}


def raw_path(model=MODEL, start=START, end=END) -> Path:
    return EXT / f"open_meteo_{model}_{start}_{end}.json"


def cameras() -> pd.DataFrame:
    return (pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
            .assign(_n=lambda d: d.camera_id.astype(int)).sort_values("_n").drop(columns="_n")
            .reset_index(drop=True))


def fetch(model=MODEL, start=START, end=END, out: Path | None = None) -> Path:
    import requests
    out = out or raw_path(model, start, end)
    cam = cameras()
    end_ = pd.Timestamp(end) + pd.Timedelta(days=1)           # +1 วัน: ต้องใช้ฝนชั่วโมง 00:00 ของวันถัดไปด้วย
    params = {"latitude": ",".join(f"{v:.4f}" for v in cam.latitude),
              "longitude": ",".join(f"{v:.4f}" for v in cam.longitude),
              "start_date": start, "end_date": end_.strftime("%Y-%m-%d"),
              "hourly": ",".join(VARS), "timezone": "Asia/Bangkok", "models": model}
    r = requests.get(URL, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict):
        data = [data]
    for d, cid in zip(data, cam.camera_id):
        d["camera_id"] = cid
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


def to_table(path: Path) -> pd.DataFrame:
    """ไฟล์ดิบ → 1 แถว/กล้อง/ชั่วโมง · precip เลื่อนให้เป็นฝน "ระหว่าง" ชั่วโมงนั้น"""
    rows = []
    for d in json.loads(Path(path).read_text(encoding="utf-8")):
        h = pd.DataFrame({"time": pd.to_datetime(d["hourly"]["time"]), **{v: d["hourly"][k] for k, v in VARS.items()}})
        h["precip_mm"] = h["precip_mm"].shift(-1)              # ค่าที่ HH+1:00 = ฝน HH:00–HH+1:00
        h["camera_id"] = str(d["camera_id"])
        h["cell"] = f'{d["latitude"]:.4f},{d["longitude"]:.4f}'
        rows.append(h)
    t = pd.concat(rows, ignore_index=True).dropna(subset=["precip_mm"])
    t["date"] = t.time.dt.strftime("%Y-%m-%d")
    t["hour"] = t.time.dt.hour
    return t[["camera_id", "date", "hour", "precip_mm", "temp_c", "cloud_pct", "cell"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    p = raw_path()
    if a.force or not p.exists():
        print("เขียน", fetch())
    t = to_table(p)
    t = t[(t.date >= START) & (t.date <= END)]
    out = EXT / "weather_hourly.csv"
    t.to_csv(out, index=False)
    print("เขียน", out, len(t), "แถว ·", t.cell.nunique(), "ช่องกริด")
    d = t[(t.hour >= 6) & (t.hour <= 20)].groupby("date").precip_mm.mean()
    print("ฝนเฉลี่ย 06–21 น. (มม./ชม.) ต่อวัน:\n" + d.round(2).to_string())
