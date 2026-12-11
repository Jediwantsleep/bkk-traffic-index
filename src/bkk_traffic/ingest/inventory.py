"""ระยะ 1: ทำบัญชีภาพ (bronze/inventory) — 1 แถวต่อ 1 ภาพ

อ่านทุกไฟล์ใน <RAW>/cctv_images/<camera_id>/*.jpg แล้วเก็บ:
  camera_id, file, ts (เวลาจากชื่อไฟล์, ถือเป็นเวลาท้องถิ่นกรุงเทพฯ), bytes,
  ok (เปิดภาพได้), width, height, md5, dhash (perceptual hash 64 bit),
  brightness / contrast (ค่าเฉลี่ย / ส่วนเบี่ยงเบนของภาพขาวดำ), dark_frac (สัดส่วน pixel มืดมาก),
  sun_elev (มุมดวงอาทิตย์ ณ พิกัดกล้อง, องศา)

เขียนทีละกล้องเป็น <BRONZE>/inventory/camera_<id>.parquet
รันซ้ำได้: กล้องที่ทำแล้วและจำนวนไฟล์เท่าเดิมจะถูกข้าม (idempotent + incremental)

    python -m bkk_traffic.ingest.inventory [--max-seconds 150] [--workers 4] [--cameras 1028 1039]
"""
import argparse
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from astral import Observer
from astral.sun import elevation
from PIL import Image

from bkk_traffic.paths import BRONZE, RAW

BKK_TZ = "Asia/Bangkok"
IMG_EXT = {".jpg", ".jpeg", ".png"}
NAME_RE = re.compile(r"^(?P<cam>\d+)_.*_(?P<date>\d{8})_(?P<time>\d{6})\.(jpe?g|png)$", re.I)


def load_cameras() -> pd.DataFrame:
    return pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})


def image_row(path: Path, lat: float, lon: float) -> dict:
    m = NAME_RE.match(path.name)
    ts = pd.Timestamp(datetime.strptime(m["date"] + m["time"], "%Y%m%d%H%M%S")).tz_localize(BKK_TZ) if m else pd.NaT
    raw = path.read_bytes()
    row = {
        "camera_id": path.parent.name,
        "file": path.name,
        "ts": ts,
        "bytes": len(raw),
        "md5": hashlib.md5(raw).hexdigest(),
        "name_ok": m is not None,
        "ok": False,
        "width": None, "height": None, "dhash": None,
        "brightness": None, "contrast": None, "dark_frac": None,
        "sun_elev": float(elevation(Observer(lat, lon), ts.to_pydatetime())) if m else None,
    }
    try:
        with Image.open(path) as im:
            im.load()
            row["width"], row["height"] = im.size
            row["dhash"] = str(imagehash.dhash(im))
            g = np.asarray(im.convert("L"), dtype=np.float32)
        row["brightness"] = float(g.mean())
        row["contrast"] = float(g.std())
        row["dark_frac"] = float((g < 20).mean())
        row["ok"] = True
    except Exception:  # ไฟล์เสีย / ตัดกลางคัน
        pass
    return row


def run(max_seconds: float, only: list[str] | None, workers: int = 4) -> None:
    cams = load_cameras().set_index("camera_id")
    out_dir = BRONZE / "inventory"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_root = RAW / "cctv_images"
    start = time.time()
    todo = sorted(p for p in img_root.iterdir() if p.is_dir() and (not only or p.name in only))
    pending = []
    for cam_dir in todo:
        # กรองด้วยนามสกุล ไม่ใช้ is_file(): stat ทีละไฟล์ช้ามากบนโฟลเดอร์ที่ mount มาจาก Windows
        files = sorted(f for f in cam_dir.iterdir() if f.suffix.lower() in IMG_EXT)
        out = out_dir / f"camera_{cam_dir.name}.parquet"
        if not (out.exists() and len(pd.read_parquet(out, columns=["file"])) == len(files)):
            pending.append((cam_dir, files, out))

    def one(item):
        cam_dir, files, out = item
        if time.time() - start > max_seconds:
            return 0
        lat, lon = (cams.loc[cam_dir.name, ["latitude", "longitude"]] if cam_dir.name in cams.index
                    else (13.75, 100.5))  # กล้องที่ไม่มีใน cctv_info: ใช้พิกัดกลางกรุงเทพฯ (แจ้งในรายงาน)
        df = pd.DataFrame([image_row(f, float(lat), float(lon)) for f in files])
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(out)  # เขียนเสร็จค่อยเปลี่ยนชื่อ กันไฟล์ครึ่ง ๆ ถ้าถูกหยุดกลางคัน
        print(f"camera {cam_dir.name}: {len(df)} images, {time.time() - start:.0f}s", flush=True)
        return 1

    with ThreadPoolExecutor(max_workers=workers) as ex:  # งานหนักคืออ่านไฟล์ (I/O) จึงใช้ thread ได้
        done = sum(ex.map(one, pending))
    print(f"done {done}, already done {len(todo) - len(pending)}, remaining {len(pending) - done}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.max_seconds, a.cameras, a.workers)
