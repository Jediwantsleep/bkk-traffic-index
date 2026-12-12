"""ระยะ 3: ตรวจจับรถ/คนด้วย YOLO → silver/detections (1 แถวต่อ 1 กล่อง)

เก็บทุกกล่องที่ confidence >= --conf (ค่าต่ำไว้ก่อน 0.05) จะได้เลือก threshold ทีหลังโดยไม่ต้องรันใหม่
คลาส COCO ที่เก็บ: person, bicycle, car, motorcycle, bus, truck
ผลแยกตามชุดตั้งค่า: data/silver/detections/<model>_<imgsz>/
  boxes_camera_<id>.parquet   กล่องทั้งหมดของกล้องนั้น
  images_camera_<id>.parquet  ทุกภาพที่ประมวลผลแล้ว (รวมภาพที่ไม่เจออะไร) + จำนวนกล่อง
รันซ้ำได้: กล้องที่ทำครบแล้วถูกข้าม

ตัวอย่าง (Windows + การ์ดจอ NVIDIA):
    python -m bkk_traffic.detect.yolo --model yolo11m.pt --imgsz 640 --device 0
    python -m bkk_traffic.detect.yolo --model yolo11m.pt --cameras 1815 141 --dates 2026-08-26
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from bkk_traffic.paths import RAW, SILVER

COCO_KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def detect_paths(model, paths: list[Path], imgsz: int, conf: float, device, batch: int) -> tuple[pd.DataFrame, list[int]]:
    """ตรวจจับภาพชุดหนึ่ง คืน (ตารางกล่อง, จำนวนกล่องต่อภาพ)"""
    rows, counts = [], []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        results = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, classes=list(COCO_KEEP),
                                device=device, verbose=False)
        for p, r in zip(chunk, results):
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy()
            cls = b.cls.cpu().numpy().astype(int)
            cf = b.conf.cpu().numpy()
            counts.append(len(cls))
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, cf):
                rows.append({"file": p.name, "cls": COCO_KEEP[c], "conf": float(s),
                             "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)})
    df = pd.DataFrame(rows, columns=["file", "cls", "conf", "x1", "y1", "x2", "y2"])
    # กล้องที่ไม่เจออะไรเลย: กำหนดชนิดคอลัมน์ ไม่งั้น parquet ได้คอลัมน์ชนิด null
    return df.astype({"file": str, "cls": str, "conf": float, "x1": float, "y1": float, "x2": float, "y2": float}), counts


def run(model_name: str, imgsz: int, conf: float, device, batch: int,
        cameras: list[str] | None, dates: list[str] | None, max_seconds: float) -> None:
    from ultralytics import YOLO  # import ช้า จึง import ตอนใช้

    q = pd.read_parquet(SILVER / "quality.parquet")
    q = q[q["usable"]]
    if cameras:
        q = q[q["camera_id"].isin(cameras)]
    if dates:
        q = q[q["date"].astype(str).isin(dates)]
    tag = f"{Path(model_name).stem}_{imgsz}"
    out_dir = SILVER / "detections" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_name)
    start = time.time()
    for cam, g in q.groupby("camera_id"):
        img_out = out_dir / f"images_camera_{cam}.parquet"
        if img_out.exists() and set(pd.read_parquet(img_out, columns=["file"])["file"]) >= set(g["file"]):
            continue
        if time.time() - start > max_seconds:
            print("time limit reached")
            break
        paths = [RAW / "cctv_images" / cam / f for f in g["file"]]
        t0 = time.time()
        boxes, counts = detect_paths(model, paths, imgsz, conf, device, batch)
        boxes.insert(0, "camera_id", cam)
        imgs = g[["camera_id", "file", "ts"]].assign(n_boxes=counts)
        boxes.to_parquet(out_dir / f"boxes_camera_{cam}.parquet", index=False)
        imgs.to_parquet(img_out, index=False)  # เขียนไฟล์นี้ทีหลังสุด = เครื่องหมายว่ากล้องนี้เสร็จแล้ว
        dt = time.time() - t0
        print(f"[{tag}] camera {cam}: {len(paths)} images, {len(boxes)} boxes, {1000 * dt / len(paths):.0f} ms/img", flush=True)
    print(f"[{tag}] done in {time.time() - start:.0f}s → {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default=None, help="0 = การ์ดจอตัวแรก, cpu = CPU, ไม่ใส่ = เลือกให้อัตโนมัติ")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--dates", nargs="*")
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    run(a.model, a.imgsz, a.conf, a.device, a.batch, a.cameras, a.dates, a.max_seconds)
