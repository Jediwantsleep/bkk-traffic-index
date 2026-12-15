"""ขอบเขต 50 เขตของกรุงเทพฯ → กล้องอยู่เขตไหน / กลุ่มเขตไหน (ใช้ทำดัชนีรายเขตในระยะ 5)

แหล่งข้อมูล: Overture Maps "divisions" (subtype = county, region = TH-10 กรุงเทพฯ)
  - ข้อมูลต้นทางมาจาก OpenStreetMap (ใบอนุญาต ODbL: ต้องให้เครดิต "© OpenStreetMap contributors, Overture Maps")
  - อ่านจาก S3 สาธารณะของ Overture (ไม่ต้องมี key) ด้วย pyarrow กรองตาม bbox → โหลดแค่ ~MB
  - ใช้ Overture แทน Overpass API เพราะเครื่องที่ใช้พัฒนาเข้า Overpass ไม่ได้ และ Overture เป็นไฟล์ parquet ระบุ release ได้ (ทำซ้ำได้)

เขียน data/external/bkk_districts.geojson (gitignore อยู่ใน data/)

    python -m bkk_traffic.scrape.districts              # ดาวน์โหลด (ข้ามถ้ามีไฟล์แล้ว) + พิมพ์จำนวนกล้องต่อเขต
    python -m bkk_traffic.scrape.districts --force      # ดาวน์โหลดใหม่ (release ล่าสุด)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.paths import DATA, RAW

BUCKET = "overturemaps-us-west-2"
OUT = DATA / "external" / "bkk_districts.geojson"
BBOX = (100.3, 13.45, 100.95, 14.0)   # xmin, ymin, xmax, ymax ครอบกรุงเทพฯ

# Overture มีแต่ชื่ออังกฤษ → ชื่อไทย + กลุ่มเขต 6 กลุ่มของ กทม. (ใช้รวมเขตที่มีกล้องน้อย)
GROUPS = {
    "กรุงเทพกลาง": {"Phra Nakhon": "พระนคร", "Pom Prap Sattru Phai": "ป้อมปราบศัตรูพ่าย", "Samphanthawong": "สัมพันธวงศ์",
                    "Dusit": "ดุสิต", "Bang Sue": "บางซื่อ", "Phaya Thai": "พญาไท", "Ratchathewi": "ราชเทวี",
                    "Din Daeng": "ดินแดง", "Huai Khwang": "ห้วยขวาง", "Wang Thonglang": "วังทองหลาง"},
    "กรุงเทพใต้": {"Pathum Wan": "ปทุมวัน", "Bang Rak": "บางรัก", "Sathon": "สาทร", "Bang Kho Laem": "บางคอแหลม",
                   "Yan Nawa": "ยานนาวา", "Khlong Toei": "คลองเตย", "Vadhana": "วัฒนา", "Phra Khanong": "พระโขนง",
                   "Bang Na": "บางนา", "Suan Luang": "สวนหลวง"},
    "กรุงเทพเหนือ": {"Chatuchak": "จตุจักร", "Bang Khen": "บางเขน", "Don Mueang": "ดอนเมือง", "Lak Si": "หลักสี่",
                     "Sai Mai": "สายไหม", "Lat Phrao": "ลาดพร้าว", "Bueng Kum": "บึงกุ่ม"},
    "กรุงเทพตะวันออก": {"Min Buri": "มีนบุรี", "Lat Krabang": "ลาดกระบัง", "Nong Chok": "หนองจอก",
                        "Khlong Sam Wa": "คลองสามวา", "Khan Na Yao": "คันนายาว", "Saphan Sung": "สะพานสูง",
                        "Bang Kapi": "บางกะปิ", "Prawet": "ประเวศ"},
    "กรุงธนเหนือ": {"Thon Buri": "ธนบุรี", "Khlong San": "คลองสาน", "Bangkok Noi": "บางกอกน้อย",
                    "Bangkok Yai": "บางกอกใหญ่", "Bang Phlat": "บางพลัด", "Taling Chan": "ตลิ่งชัน",
                    "Thawi Watthana": "ทวีวัฒนา"},
    "กรุงธนใต้": {"Phasi Charoen": "ภาษีเจริญ", "Bang Khae": "บางแค", "Nong Khaem": "หนองแขม", "Bang Bon": "บางบอน",
                  "Bang Khun Thian": "บางขุนเทียน", "Chom Thong": "จอมทอง", "Rat Burana": "ราษฎร์บูรณะ",
                  "Thung Khru": "ทุ่งครุ"},
}
TH_NAME = {en: th for g in GROUPS.values() for en, th in g.items()}
ZONE = {en: z for z, g in GROUPS.items() for en in g}


def latest_release() -> str:
    import pyarrow.fs as pfs
    fs = pfs.S3FileSystem(anonymous=True, region="us-west-2")
    infos = fs.get_file_info(pfs.FileSelector(f"{BUCKET}/release/"))
    return sorted(i.base_name for i in infos if i.type == pfs.FileType.Directory)[-1]


def fetch(release: str | None = None, out: Path = OUT) -> Path:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.fs as pfs
    import shapely

    release = release or latest_release()
    fs = pfs.S3FileSystem(anonymous=True, region="us-west-2")
    d = ds.dataset(f"{BUCKET}/release/{release}/theme=divisions/type=division_area/", filesystem=fs, format="parquet")
    x0, y0, x1, y1 = BBOX
    f = ((pc.field("bbox", "xmin") > x0) & (pc.field("bbox", "xmax") < x1) & (pc.field("bbox", "ymin") > y0)
         & (pc.field("bbox", "ymax") < y1) & (pc.field("country") == "TH") & (pc.field("subtype") == "county")
         & (pc.field("region") == "TH-10"))
    df = d.to_table(filter=f, columns=["id", "names", "geometry"]).to_pandas()
    if len(df) != 50:
        print(f"⚠️ ได้ {len(df)} เขต (กรุงเทพฯ มี 50) ตรวจ release {release}")
    unknown = set(df["names"].map(lambda n: n["primary"])) - set(TH_NAME)
    if unknown:
        print(f"⚠️ ชื่อเขตที่ไม่รู้จัก (ไม่มีชื่อไทย/กลุ่ม): {sorted(unknown)}")
    feats = [{"type": "Feature",
              "properties": {"district_en": r.names["primary"], "district_th": TH_NAME.get(r.names["primary"]),
                             "zone": ZONE.get(r.names["primary"]), "overture_id": r.id},
              "geometry": json.loads(shapely.to_geojson(shapely.from_wkb(r.geometry)))}
             for r in df.itertuples()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection",
                               "source": f"Overture Maps divisions release {release} (OpenStreetMap, ODbL)",
                               "features": feats}, ensure_ascii=False), encoding="utf-8")
    return out


def load(path: Path = OUT):
    """คืน (DataFrame ชื่อเขต, list ของ shapely geometry)"""
    import shapely
    fc = json.loads(path.read_text(encoding="utf-8"))
    props = pd.DataFrame([f["properties"] for f in fc["features"]])
    geoms = [shapely.from_geojson(json.dumps(f["geometry"])) for f in fc["features"]]
    return props, geoms


def assign(info: pd.DataFrame, path: Path = OUT, max_km: float = 1.0) -> pd.DataFrame:
    """กล้อง → เขต ด้วย point-in-polygon · ถ้าพิกัดตกนอกทุกเขต (เช่น อยู่บนแม่น้ำ/ขอบจังหวัด)
    ใช้เขตที่ใกล้ที่สุดถ้าห่าง ≤ max_km ไม่งั้นเป็น NaN (กล้องนอกกรุงเทพฯ)"""
    import shapely
    props, geoms = load(path)
    pts = shapely.points(info["longitude"].to_numpy(), info["latitude"].to_numpy())
    tree = shapely.STRtree(geoms)
    pi, gi = tree.query(pts, predicate="within")
    idx = np.full(len(info), -1)
    idx[pi] = gi
    how = np.where(idx >= 0, "within", "").astype(object)   # object: ไม่งั้น numpy ตัด "nearest" เหลือ 6 ตัวอักษร
    miss = np.where(idx < 0)[0]
    if len(miss):
        near, dist = tree.query_nearest(pts[miss], return_distance=True, all_matches=False)
        km = dist * 111.0                                  # องศา → กม. (โดยประมาณ ใช้แค่เป็นเกณฑ์)
        ok = km <= max_km
        idx[miss[near[0][ok]]] = near[1][ok]
        how[miss[near[0][ok]]] = "nearest"
    out = pd.DataFrame({"camera_id": info["camera_id"].astype(str).to_numpy(), "match": how})
    for col in ("district_en", "district_th", "zone"):
        out[col] = [props[col].iloc[i] if i >= 0 else None for i in idx]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--release", default=None)
    a = ap.parse_args()
    if a.force or not OUT.exists():
        print("เขียน", fetch(a.release))
    info = pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
    m = assign(info)
    print(m["match"].replace("", "ไม่พบ").value_counts().to_string())
    print(m.groupby(["zone", "district_th"]).size().to_string())
