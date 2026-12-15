"""เรื่องร้องเรียน Traffy Fondue (ทีมชัชชาติ) รอบกล้อง (ระยะ 6.3)

แหล่งข้อมูล: https://publicapi.traffy.in.th/share/teamchadchart/search (API สาธารณะ ไม่ต้องมี key)
  - robots.txt ไม่มี (404) · ใช้เฉพาะช่วง 25–31 ส.ค. 2026 · ดึงทีละ 1,000 เรื่อง (~10 ครั้ง) ไม่ดาวน์โหลดรูป
  - เก็บแค่ "ตัวนับรวม" (ต่อกล้อง, ต่อชั่วโมงทั้งเมือง) ไม่เก็บข้อความ/ที่อยู่/รูปของผู้แจ้ง
  - start/end ของ API เป็นวันที่เวลาไทย · timestamp ในผลเป็น UTC (+00) → แปลงเป็นเวลาไทยก่อนนับ
  - ⚠️ ไม่มีหมวดปัญหาในผล (problem_type_abdul ว่างทุกเรื่อง) → จัดหมวดด้วยคำค้นใน description (CATS)
    หมวดซ้อนกันได้ (1 เรื่องหลายหมวด) และพลาดได้ ใช้เปรียบเทียบเท่านั้น
  - ⚠️ ช่วงที่ API แทบไม่มีเรื่อง (เช่น 30 ส.ค. 15–20 น., 31 ส.ค. 08–11 น.) น่าจะเป็นปัญหาของระบบ ไม่ใช่ไม่มีปัญหา
    → ตัดด้วย gap_hours()

เขียน
  data/external/traffy_camera_500m.csv   1 แถว/กล้องที่มีเรื่องใน 500 ม.: n_all + n_<หมวด>
  data/external/traffy_city_hourly.csv   1 แถว/ชั่วโมงไทยที่มีเรื่อง: n_all + n_<หมวด> ทั้งเมือง

    python -m bkk_traffic.scrape.traffy
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.paths import DATA, RAW

URL = "https://publicapi.traffy.in.th/share/teamchadchart/search"
EXT = DATA / "external"
START, END = "2026-08-25", "2026-08-31"
RADIUS_M = 500
CATS = {
    "traffic": r"จราจร|รถติด|สัญญาณไฟ|ไฟแดง|ไฟเขียว|ทางม้าลาย|ฝ่าฝืน|ย้อนศร",
    "road": r"ถนน.{0,15}(?:ชำรุด|พัง|หลุม|ทรุด|แตก)|หลุม|บ่อ|ผิวจราจร|ฝาท่อ",
    "flood": r"น้ำท่วม|น้ำขัง|ท่วมขัง|ระบายน้ำ|ท่อตัน|ท่อระบาย",
    "parking": r"จอดรถ|จอดซ้อน|จอดขวาง|จอดกีดขวาง|จอดบน|รถจอด",
    "obstacle": r"กีดขวาง|สิ่งกีดขวาง|วางของ|ตั้งร้าน|หาบเร่|แผงลอย",
    "sidewalk": r"ทางเท้า|ฟุตบาท|ฟุตปาธ",
    "construction": r"ก่อสร้าง|ขุดถนน|งานซ่อม|เบี่ยง",
    "light": r"ไฟฟ้า.{0,10}(?:ดับ|เสีย)|ไฟส่องสว่าง|ไฟทาง|ไฟดับ",
}
TRAFFIC_RELATED = ["traffic", "parking", "obstacle", "road"]
COLS = ["n_all"] + [f"n_{c}" for c in CATS]


def fetch(start=START, end=END, page=1000) -> pd.DataFrame:
    import requests
    rows, off = [], 0
    while True:
        r = requests.get(URL, params={"limit": page, "offset": off, "start": start, "end": end}, timeout=60)
        r.raise_for_status()
        res = r.json()["results"]
        rows += [{"ticket_id": x["ticket_id"], "timestamp": x["timestamp"], "lon": float(x["coords"][0]),
                  "lat": float(x["coords"][1]), "description": x.get("description") or ""} for x in res]
        if len(res) < page:
            break
        off += page
    return pd.DataFrame(rows)


def classify(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    ts = pd.to_datetime(t["timestamp"], utc=True, format="ISO8601").dt.tz_convert("Asia/Bangkok")
    t["date"], t["hour"] = ts.dt.strftime("%Y-%m-%d"), ts.dt.hour
    for c, pat in CATS.items():
        t[f"n_{c}"] = t["description"].str.contains(pat, regex=True).astype(int)
    t["n_all"] = 1
    return t


def nearest_camera(t: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """ระยะ (ม.) ถึงกล้องใกล้สุด (equirectangular ที่ละติจูด 13.76)"""
    cx, cy = np.cos(np.radians(13.76)) * 111_320, 110_574
    dx = (t["lon"].to_numpy()[:, None] - info["longitude"].to_numpy()[None]) * cx
    dy = (t["lat"].to_numpy()[:, None] - info["latitude"].to_numpy()[None]) * cy
    d = np.hypot(dx, dy)
    j = d.argmin(1)
    return t.assign(camera_id=info["camera_id"].astype(str).to_numpy()[j], dist_m=d[np.arange(len(t)), j])


def aggregate(t: pd.DataFrame, info: pd.DataFrame, start=START, end=END, radius_m=RADIUS_M):
    t = classify(t)
    t = t[(t["date"] >= start) & (t["date"] <= end)]
    t = nearest_camera(t, info)
    cam = t[t["dist_m"] <= radius_m].groupby("camera_id")[COLS].sum().reset_index()
    t["date_hour"] = t["date"] + "T" + t["hour"].map("{:02d}".format)
    city = t.groupby("date_hour")[COLS].sum().reset_index()
    return cam, city


def load_city(path: Path = EXT / "traffy_city_hourly.csv") -> pd.DataFrame:
    """ชั่วโมงไทยครบ 24 ชม./วัน (ชั่วโมงที่ไม่มีเรื่อง = 0)"""
    c = pd.read_csv(path)
    c["date"], c["hour"] = c["date_hour"].str[:10], c["date_hour"].str[11:13].astype(int)
    full = pd.MultiIndex.from_product([sorted(c["date"].unique()), range(24)], names=["date", "hour"]).to_frame(index=False)
    return full.merge(c.drop(columns="date_hour"), how="left").fillna(0)


def load_camera(info: pd.DataFrame, path: Path = EXT / "traffy_camera_500m.csv") -> pd.DataFrame:
    p = pd.read_csv(path, dtype={"camera_id": str})
    out = info[["camera_id"]].astype(str).merge(p, how="left").fillna(0)
    out["n_traffic_related"] = out[[f"n_{c}" for c in TRAFFIC_RELATED]].sum(axis=1)
    return out


def gap_hours(city: pd.DataFrame, frac: float = 0.4, hours=(7, 20)) -> pd.Series:
    """ชั่วโมงกลางวันที่มีเรื่อง < frac × มัธยฐานของชั่วโมงเดียวกัน = ระบบน่าจะล่ม (True)"""
    day = city["hour"].between(*hours)
    med = city[day].groupby("hour")["n_all"].median()
    return day & (city["n_all"] < frac * city["hour"].map(med))


if __name__ == "__main__":
    info = pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
    raw = fetch()
    cam, city = aggregate(raw, info)
    EXT.mkdir(parents=True, exist_ok=True)
    cam.to_csv(EXT / "traffy_camera_500m.csv", index=False)
    city.to_csv(EXT / "traffy_city_hourly.csv", index=False)
    print(f"{len(raw)} เรื่อง · {cam['n_all'].sum()} เรื่องใน {RADIUS_M} ม. ของ {len(cam)} กล้อง")
    print(city[COLS].sum().to_string())
