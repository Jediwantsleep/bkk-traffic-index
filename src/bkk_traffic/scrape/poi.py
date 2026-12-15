"""POI รอบกล้อง จาก Overture Maps "places" (ระยะ 6.2)

แหล่งข้อมูล: Overture Maps places (S3 สาธารณะ ไม่ต้องมี key) ใบอนุญาต CDLA-Permissive-2.0
  (ต้นทาง: Meta, Microsoft ฯลฯ ไม่ใช่ OSM ล้วน) → เครดิต "© Overture Maps Foundation"
  - ใช้แทน Overpass API เพราะเครื่องพัฒนาเข้า Overpass ไม่ได้ และระบุ release ได้ (ทำซ้ำได้)
  - ⚠️ ข้อมูลมาจากแพลตฟอร์ม (Facebook pages ฯลฯ) → ร้านเล็กซ้ำ/ปิดแล้วปนได้ ใช้ confidence ≥ MIN_CONF
    และ operating_status ≠ closed · ใช้เป็น "ความหนาแน่นเชิงเปรียบเทียบ" ระหว่างกล้อง ไม่ใช่จำนวนจริง

เขียน
  data/external/places_bkk.parquet   POI ทั้งหมดใน bbox รอบกล้อง (id, name, lon, lat, top, basic, confidence)
  data/external/camera_poi.csv       1 แถว/กล้อง: จำนวน POI ใน RADIUS_M แยกหมวดบนสุด + รวม + สัดส่วน
                                      + ระยะถึงสถานีรถไฟ/รถไฟฟ้าที่ใกล้สุด (จาก OSM ด้านล่าง)
  data/external/osm_rail_stations.csv สถานีรถไฟ + BTS/MRT/ARL/สายสีแดง/โมโนเรล ที่เปิดแล้ว จาก OpenStreetMap
     (Overpass API, ODbL → "© OpenStreetMap contributors") ตัดที่มีแท็ก construction/proposed/disused
     ใช้ OSM แทน Overture เพราะ train_station ของ Overture ปนขยะ (ร้านกาแฟ, "Hua Hin Railway Station" กลางกรุงเทพฯ)

    python -m bkk_traffic.scrape.poi [--force] [--radius 500]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.paths import DATA, RAW
from bkk_traffic.scrape.districts import BUCKET, latest_release

EXT = DATA / "external"
PLACES = EXT / "places_bkk.parquet"
OUT = EXT / "camera_poi.csv"
RADIUS_M = 500
MIN_CONF = 0.5
STATIONS = EXT / "osm_rail_stations.csv"
OVERPASS = "https://overpass-api.de/api/interpreter"
STATION_BBOX = (13.60, 100.35, 13.90, 100.70)   # s, w, n, e
PAD = 0.02          # องศา (~2 กม.) รอบ bbox ของกล้อง
# หมวดบนสุดของ Overture taxonomy ที่ใช้ (ที่เหลือรวมเป็น other)
TOPS = ["food_and_drink", "shopping", "services_and_business", "lifestyle_services", "travel_and_transportation",
        "cultural_and_historic", "lodging", "education", "health_care", "community_and_government"]


def cameras() -> pd.DataFrame:
    return pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})


def fetch(info: pd.DataFrame, release: str | None = None, out: Path = PLACES) -> Path:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.fs as pfs
    import shapely

    release = release or latest_release()
    fs = pfs.S3FileSystem(anonymous=True, region="us-west-2")
    d = ds.dataset(f"{BUCKET}/release/{release}/theme=places/type=place/", filesystem=fs, format="parquet")
    x0, x1 = info.longitude.min() - PAD, info.longitude.max() + PAD
    y0, y1 = info.latitude.min() - PAD, info.latitude.max() + PAD
    f = ((pc.field("bbox", "xmin") > x0) & (pc.field("bbox", "xmax") < x1)
         & (pc.field("bbox", "ymin") > y0) & (pc.field("bbox", "ymax") < y1))
    df = d.to_table(filter=f, columns=["id", "geometry", "names", "basic_category", "taxonomy", "confidence",
                                       "operating_status"]).to_pandas()
    pts = shapely.from_wkb(df["geometry"])
    hier = df["taxonomy"].map(lambda t: list(t["hierarchy"]) if t is not None and t.get("hierarchy") is not None else [])
    p = pd.DataFrame({"id": df["id"], "name": df["names"].map(lambda n: n["primary"] if n is not None else None),
                      "lon": shapely.get_x(pts), "lat": shapely.get_y(pts),
                      "top": hier.map(lambda h: h[0] if len(h) else None), "basic": df["basic_category"],
                      "confidence": df["confidence"], "status": df["operating_status"]})
    p.attrs["release"] = release
    out.parent.mkdir(parents=True, exist_ok=True)
    p.to_parquet(out, index=False)
    (out.with_suffix(".release.txt")).write_text(f"Overture Maps places release {release}\n", encoding="utf-8")
    return out


def fetch_stations(out: Path = STATIONS) -> Path:
    import requests
    s, w, n, e = STATION_BBOX
    q = (f'[out:json][timeout:60];(node["railway"="station"]({s},{w},{n},{e});'
         f'node["public_transport"="station"]["station"~"subway|light_rail|monorail"]({s},{w},{n},{e}););out body;')
    r = requests.post(OVERPASS, data={"data": q}, timeout=90)
    r.raise_for_status()
    bad = ("construction", "proposed", "disused", "abandoned")
    rows = [{"osm_id": el["id"], "lat": round(el["lat"], 5), "lon": round(el["lon"], 5),
             "station": el["tags"].get("station", "train"), "network": el["tags"].get("network", ""),
             "name": el["tags"].get("name:en") or el["tags"].get("name")}
            for el in r.json()["elements"]
            if not any(b in k or b in str(v) for k, v in el["tags"].items() for b in bad)]
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def _local_xy(lat, lon, lat0):
    """องศา → เมตร (equirectangular, พอสำหรับรัศมีไม่กี่กม.)"""
    return (np.radians(lon) * np.cos(np.radians(lat0)) * 6_371_000, np.radians(lat) * 6_371_000)


def features(info: pd.DataFrame, places: pd.DataFrame, stations: pd.DataFrame, radius_m: float = RADIUS_M,
             min_conf: float = MIN_CONF) -> pd.DataFrame:
    from scipy.spatial import cKDTree
    p = places[(places["confidence"] >= min_conf) & (places["status"].fillna("open") != "closed")].copy()
    lat0 = info["latitude"].mean()
    px, py = _local_xy(p["lat"].to_numpy(), p["lon"].to_numpy(), lat0)
    cx, cy = _local_xy(info["latitude"].to_numpy(), info["longitude"].to_numpy(), lat0)
    tree = cKDTree(np.column_stack([px, py]))
    near = tree.query_ball_point(np.column_stack([cx, cy]), r=radius_m)
    top = p["top"].where(p["top"].isin(TOPS), "other").to_numpy()
    rows = []
    for cid, idx in zip(info["camera_id"].astype(str), near):
        c = pd.Series(top[idx]).value_counts()
        rows.append({"camera_id": cid, "poi_total": len(idx), **{f"n_{t}": int(c.get(t, 0)) for t in TOPS + ["other"]}})
    out = pd.DataFrame(rows)
    for t in TOPS:
        out[f"share_{t}"] = out[f"n_{t}"] / out["poi_total"].replace(0, np.nan)
    st = stations
    sx, sy = _local_xy(st["lat"].to_numpy(), st["lon"].to_numpy(), lat0)
    dist, j = cKDTree(np.column_stack([sx, sy])).query(np.column_stack([cx, cy]))
    out["station_m"] = dist.round(0)
    out["station_name"] = st["name"].to_numpy()[j]
    out["radius_m"] = radius_m
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--release", default=None)
    ap.add_argument("--radius", type=float, default=RADIUS_M)
    a = ap.parse_args()
    info = cameras()
    if a.force or not PLACES.exists():
        print("เขียน", fetch(info, a.release))
    if a.force or not STATIONS.exists():
        print("เขียน", fetch_stations())
    f = features(info, pd.read_parquet(PLACES), pd.read_csv(STATIONS), a.radius)
    f.to_csv(OUT, index=False)
    print("เขียน", OUT)
    print(f[["poi_total", "station_m"]].describe().round(0).to_string())
