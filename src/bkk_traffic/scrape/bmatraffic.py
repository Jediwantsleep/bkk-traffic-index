"""เก็บภาพกล้อง CCTV เพิ่มจาก bmatraffic.com (ระยะ 6.4) — ภาพนิ่งปัจจุบันของกล้องชุดเดียวกับ dataset

เงื่อนไขเว็บ (เช็ก 15 ธ.ค. 2026): ไม่มี robots.txt (404), ไม่มีหน้า terms แยก ประกาศหน้าแรก:
  "ข้อมูลบน BMA Traffic จัดทำขึ้นเพื่อให้ข้อมูลข่าวสารแก่สาธารณชน ห้ามมิให้นำไปใช้เพื่อประโยชน์ทางการค้าโดยมิได้รับอนุญาต"
  → ใช้เพื่องานไม่เชิงพาณิชย์ได้ · เก็บช้า ๆ (ทีละกล้อง หน่วง DELAY_S วินาที) · ภาพเก็บในเครื่องเท่านั้น ห้าม commit
  · เครดิต: สำนักการจราจรและขนส่ง กรุงเทพมหานคร

วิธีที่เว็บส่งภาพ (ดูจาก index.aspx / PlayVideo.aspx):
  1. GET PlayVideo.aspx?ID=<camera_id>   → เปิด session ของกล้องนั้น (ไม่เปิดก่อน show.aspx จะได้ภาพแทน ~1.5 KB)
  2. GET show.aspx?image=<camera_id>&time=<ms> → JPEG 352×288 (เท่ากับ dataset)

เขียน
  <RAW>/bmatraffic/<camera_id>/<camera_id>_<จุด>_<ทิศ>_<YYYYMMDD>_<HHMMSS>.jpg   (ชื่อแบบเดียวกับ dataset)
     แยกจาก cctv_images/ ของวิชา เพื่อไม่ให้ผลระยะ 1–6 เปลี่ยนเมื่อรัน pipeline ใหม่ · จะรวมค่อยตัดสินทีหลัง
  <RAW>/bmatraffic/collect_log.csv   1 แถว/กล้อง/รอบ: เวลา, สถานะ, ขนาด, md5, บันทึกไหม
     status: ok · same (md5 เท่าภาพก่อนหน้า = กล้องค้าง ไม่บันทึกซ้ำ) · placeholder (ภาพแทน/เล็กผิดปกติ) · error

    python -m bkk_traffic.scrape.bmatraffic --once              # 1 รอบ (~4 นาที 100 กล้อง) ใช้กับ Task Scheduler ทุก 15 นาที
    python -m bkk_traffic.scrape.bmatraffic --once --cams 11 18 # ทดสอบไม่กี่กล้อง
    python -m bkk_traffic.scrape.bmatraffic --loop 15           # วนเองทุก 15 นาที (ต้องเปิดหน้าต่างทิ้งไว้)
"""
import argparse
import csv
import datetime as dt
import hashlib
import re
import time
from pathlib import Path

import pandas as pd

from bkk_traffic.paths import RAW

BASES = ["http://bmatraffic.com", "http://www.bmatraffic.com"]   # https ใช้ไม่ได้ · browser ถูกพาไป bmatraffic.com (ไม่มี www)
OUT = RAW / "bmatraffic"
LOG = OUT / "collect_log.csv"
DELAY_S = 2.0                             # หน่วงระหว่างกล้อง (สุภาพกับเว็บ)
MIN_BYTES = 3000                          # ภาพแทน "ไม่มี session/กล้องเสีย" ~1.5 KB
HOURS = (6, 21)                           # เก็บเฉพาะ 06:00–21:59 เหมือน dataset (เปลี่ยนด้วย --all-day)
UA = "bkk-traffic-index/0.1 (non-commercial research; low-rate)"
LOG_COLS = ["ts", "camera_id", "status", "bytes", "md5", "file"]


def _slug(s: str) -> str:
    return re.sub(r"[\s/\\:*?\"<>|_]+", "-", str(s).strip()).strip("-") or "-"


def cameras(only: list[str] | None = None) -> pd.DataFrame:
    info = pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
    if only:
        info = info[info["camera_id"].isin(only)]
    return info


def last_md5(log: Path = LOG) -> dict[str, str]:
    """md5 ของภาพล่าสุดที่บันทึก ต่อกล้อง (ใช้จับกล้องค้าง)"""
    if not log.exists():
        return {}
    d = pd.read_csv(log, dtype=str)
    d = d[d["status"] == "ok"]
    return d.groupby("camera_id")["md5"].last().to_dict()


def fetch_one(sess, cam: str, timeout: float = 20, base: str | None = None) -> bytes:
    base = base or BASES[0]
    # หน้าเว็บเปิด PlayVideo ใน iframe ของ index.aspx และโหลดภาพจากใน PlayVideo → ส่ง Referer แบบเดียวกัน
    sess.get(f"{base}/PlayVideo.aspx", params={"ID": cam}, timeout=timeout,
             headers={"Referer": f"{base}/index.aspx"})
    r = sess.get(f"{base}/show.aspx", params={"image": cam, "time": int(time.time() * 1000)}, timeout=timeout,
                 headers={"Referer": f"{base}/PlayVideo.aspx?ID={cam}", "Accept": "image/*,*/*;q=0.8"})
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/"):
        raise ValueError(f"ไม่ใช่ภาพ: {r.headers.get('content-type')}")
    return r.content


def pick_base(sess, timeout: float = 15) -> str:
    """ใช้โดเมนแรกที่ตอบได้ · ถ้าไม่มีอันไหนตอบ พิมพ์สาเหตุแล้วใช้อันแรก (แต่ละกล้องจะจด error ไว้)"""
    for b in BASES:
        try:
            sess.get(f"{b}/index.aspx", timeout=timeout).raise_for_status()
            return b
        except Exception as e:
            print(f"เข้า {b} ไม่ได้: {type(e).__name__}: {str(e)[:200]}")
    return BASES[0]


def run_once(only: list[str] | None = None, out: Path = OUT, delay: float = DELAY_S, all_day: bool = False) -> pd.DataFrame:
    import requests
    now = dt.datetime.now()                               # เครื่องผู้ใช้อยู่เวลาไทย (ชื่อไฟล์ใช้เวลาไทยแบบ dataset)
    if not all_day and not (HOURS[0] <= now.hour <= HOURS[1]):
        print(f"{now:%H:%M} นอกช่วง {HOURS[0]:02d}:00–{HOURS[1]:02d}:59 ข้าม (ใช้ --all-day ถ้าจะเก็บกลางคืน)")
        return pd.DataFrame(columns=LOG_COLS)
    out.mkdir(parents=True, exist_ok=True)
    prev = last_md5(out / "collect_log.csv")
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    base = pick_base(sess)
    rows = []
    for c in cameras(only).itertuples():
        cam, ts = c.camera_id, dt.datetime.now()
        row = {"ts": ts.isoformat(timespec="seconds"), "camera_id": cam, "status": "", "bytes": 0, "md5": "", "file": ""}
        try:
            img = fetch_one(sess, cam, base=base)
            row["bytes"], row["md5"] = len(img), hashlib.md5(img).hexdigest()
            if len(img) < MIN_BYTES:
                row["status"] = "placeholder"
            elif prev.get(cam) == row["md5"]:
                row["status"] = "same"
            else:
                name = f"{cam}_{_slug(c.location)}_{_slug(c.location_detail)}_{ts:%Y%m%d_%H%M%S}.jpg"
                p = out / cam / name
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(img)
                row["status"], row["file"] = "ok", f"{cam}/{name}"
        except Exception as e:                            # เว็บล่ม/timeout: จดไว้ แล้วไปกล้องถัดไป
            row["status"] = f"error: {type(e).__name__}: {str(e)[:150]}"
        rows.append(row)
        time.sleep(delay)
    log = out / "collect_log.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    d = pd.DataFrame(rows)
    print(f"{now:%Y-%m-%d %H:%M} {len(d)} กล้อง: " + d["status"].str.split(":").str[0].value_counts().to_dict().__repr__())
    return d


def diagnose(cam: str = "11") -> None:
    """หาว่าขั้นไหนถูกตัดการเชื่อมต่อ (ไม่บันทึกภาพ)"""
    import requests
    for b in BASES:
        sess = requests.Session()
        sess.headers["User-Agent"] = UA
        for name, url, kw in [
            ("index", f"{b}/index.aspx", {}),
            ("PlayVideo", f"{b}/PlayVideo.aspx", {"params": {"ID": cam}}),
            ("PlayVideo+Referer", f"{b}/PlayVideo.aspx", {"params": {"ID": cam}, "headers": {"Referer": f"{b}/index.aspx"}}),
            ("show+Referer", f"{b}/show.aspx", {"params": {"image": cam, "time": int(time.time() * 1000)},
                                                 "headers": {"Referer": f"{b}/PlayVideo.aspx?ID={cam}"}}),
        ]:
            try:
                r = sess.get(url, timeout=15, **kw)
                print(f"{b} {name}: {r.status_code} {r.headers.get('content-type')} {len(r.content)} bytes")
            except Exception as e:
                print(f"{b} {name}: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true")
    g.add_argument("--loop", type=float, metavar="MIN", help="วนทุก MIN นาที")
    g.add_argument("--diagnose", action="store_true", help="ทดสอบทีละขั้น ไม่บันทึกภาพ")
    ap.add_argument("--cams", nargs="*")
    ap.add_argument("--delay", type=float, default=DELAY_S)
    ap.add_argument("--all-day", action="store_true")
    a = ap.parse_args()
    if a.diagnose:
        diagnose((a.cams or ["11"])[0])
    elif a.once:
        run_once(a.cams, delay=a.delay, all_day=a.all_day)
    else:
        while True:
            t0 = time.time()
            run_once(a.cams, delay=a.delay, all_day=a.all_day)
            time.sleep(max(0, a.loop * 60 - (time.time() - t0)))
