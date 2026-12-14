"""ระยะ 3: หารถจอด (กล่องที่อยู่ที่เดิมหลายภาพติดกัน) → silver/detections/<tag>/parked_camera_<id>.parquet

แนวคิดแบบ ONS: รถที่ "อยู่ที่เดิม" นานเกินรอบถ่าย (10 นาที) ไม่ใช่รถที่วิ่งผ่าน
แต่ตำแหน่งเดิมอย่างเดียวไม่พอ ตอนรถติด/รอไฟแดง ภาพถัดไปก็มีรถคันอื่นจอดตรงนั้น
จึงต้องเช็กว่า "หน้าตาเหมือนเดิม" ด้วย

ขั้นตอน (ต่อกล้อง, เรียงภาพตามเวลา):
  1. กล่องยานพาหนะ (car/bus/truck/motorcycle) conf >= track_min_conf
  2. เชื่อมกล่องกับกล่องในภาพก่อนหน้า (ย้อนได้ max_back ภาพ, ห่างไม่เกิน max_gap_min นาที)
     ถ้า IoU >= link_iou และ ภาพในกล่องต่างกัน (ค่าเฉลี่ย |ΔLab| ของภาพย่อ 16×16) <= link_max_diff
  3. กล่องที่เชื่อมกันเป็นสาย (track) → ถ้าสายยาว >= parked_min_minutes นาที = รถจอด (ทุกกล่องในสาย)

ใช้เวลาหลังภาพด้วย (ภาพถัดไป) จึงไม่ใช่ real-time แต่ค่าฐานยังเป็น point-in-time ตามเดิม
คอลัมน์: camera_id, file, box_idx (ลำดับแถวในไฟล์ boxes_camera_<id>.parquet), track_id,
         track_frames, track_minutes, parked, link_iou, link_diff
รันซ้ำได้: ข้ามกล้องที่ผลใหม่กว่าไฟล์ boxes และ config [parked] ไม่เปลี่ยน

    python -m bkk_traffic.detect.parked              # ทุกกล้อง
    python -m bkk_traffic.detect.parked --cameras 112 68 --force
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bkk_traffic import config
from bkk_traffic.paths import RAW, SILVER

VEHICLES = ("car", "bus", "truck", "motorcycle")
COLS = ["camera_id", "file", "box_idx", "track_id", "track_frames", "track_minutes", "parked", "link_iou", "link_diff"]


def _iou(b: np.ndarray, P: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(b[2], P[:, 2]) - np.maximum(b[0], P[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], P[:, 3]) - np.maximum(b[1], P[:, 1]), 0, None)
    inter = iw * ih
    area = (b[2] - b[0]) * (b[3] - b[1]) + (P[:, 2] - P[:, 0]) * (P[:, 3] - P[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def _patch(lab: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    h, w = lab.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    c = lab[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
    if c.shape[0] < 2 or c.shape[1] < 2:
        return None
    return cv2.resize(c, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def track_camera(boxes: pd.DataFrame, frames: pd.DataFrame, read_lab, p: dict) -> pd.DataFrame:
    """boxes: box_idx, file, cls, conf, x1..y2 · frames: file, ts (ภาพที่ใช้ได้ทั้งหมดของกล้อง)
    read_lab(file) → ภาพ Lab (หรือ None ถ้าเปิดไม่ได้)"""
    b = boxes[boxes["cls"].isin(VEHICLES) & (boxes["conf"] >= p["track_min_conf"])].reset_index(drop=True)
    frames = frames.sort_values("ts").reset_index(drop=True)
    by_file = {f: g for f, g in b.groupby("file")}
    n = len(b)
    uf = _UF(n)
    link_iou = np.full(n, np.nan)
    link_diff = np.full(n, np.nan)
    patches: list = [None] * n
    hist: list[tuple[pd.Timestamp, np.ndarray, np.ndarray]] = []  # (ts, ตำแหน่งแถวใน b, xyxy) ของภาพก่อน ๆ
    max_gap = pd.Timedelta(minutes=p["max_gap_min"])
    for f, ts in zip(frames["file"], frames["ts"]):
        g = by_file.get(f)
        hist = [h for h in hist if ts - h[0] <= max_gap][-p["max_back"]:]
        if g is None:
            hist.append((ts, np.empty(0, int), np.empty((0, 4))))
            continue
        lab = read_lab(f)
        rows = g.index.to_numpy()
        xyxy = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        for r, bx in zip(rows, xyxy):
            patches[r] = _patch(lab, bx) if lab is not None else None
            for _, prow, pxy in reversed(hist):  # ภาพก่อนหน้าล่าสุดก่อน
                if not len(prow):
                    continue
                iou = _iou(bx, pxy)
                j = int(iou.argmax())
                if iou[j] < p["link_iou"]:
                    continue
                a, c = patches[r], patches[prow[j]]
                d = float(np.abs(a - c).mean()) if a is not None and c is not None else np.inf
                if d <= p["link_max_diff"]:
                    uf.union(r, prow[j])
                    link_iou[r], link_diff[r] = iou[j], d
                    break
        hist.append((ts, rows, xyxy))
    ts_of = dict(zip(frames["file"], frames["ts"]))
    out = b[["file", "box_idx"]].copy()
    out["track_id"] = [uf.find(i) for i in range(n)]
    out["ts"] = out["file"].map(ts_of)
    agg = out.groupby("track_id")["ts"].agg(["min", "max", "count"])
    out["track_frames"] = out["track_id"].map(agg["count"]).astype("int32")
    out["track_minutes"] = out["track_id"].map((agg["max"] - agg["min"]).dt.total_seconds() / 60).astype(float)
    out["parked"] = out["track_minutes"] >= p["parked_min_minutes"]
    out["link_iou"], out["link_diff"] = link_iou, link_diff
    return out.drop(columns="ts")


def run(cameras: list[str] | None = None, force: bool = False, max_seconds: float = float("inf"),
        cfg: dict | None = None, silver: Path = SILVER, raw: Path = RAW) -> dict:
    cfg = cfg or config.load()
    p = cfg["parked"]
    det = silver / "detections" / cfg["detector"]["tag"]
    q = pd.read_parquet(silver / "quality.parquet", columns=["camera_id", "file", "ts", "usable"])
    q = q[q["usable"]]
    sig = json.dumps(p, sort_keys=True)
    start, done = time.time(), {}
    for img in sorted(det.glob("images_camera_*.parquet")):
        cam = img.stem.removeprefix("images_camera_")
        if cameras and cam not in cameras:
            continue
        bpath = det / f"boxes_camera_{cam}.parquet"
        out = det / f"parked_camera_{cam}.parquet"
        meta = out.with_suffix(".json")
        if (not force and out.exists() and meta.exists() and out.stat().st_mtime >= bpath.stat().st_mtime
                and meta.read_text(encoding="utf-8") == sig):
            continue
        if time.time() - start > max_seconds:
            print("time limit reached")
            break
        t0 = time.time()
        boxes = pd.read_parquet(bpath)
        boxes.insert(0, "box_idx", np.arange(len(boxes), dtype="int64"))  # = file_row_number ใน DuckDB
        done_files = set(pd.read_parquet(img, columns=["file"])["file"])
        frames = q[(q["camera_id"] == cam) & q["file"].isin(done_files)]

        def read_lab(f, cam=cam):
            im = cv2.imread(str(raw / "cctv_images" / cam / f))
            return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2LAB)

        res = track_camera(boxes, frames, read_lab, p)
        res.insert(0, "camera_id", cam)
        res = res[COLS].astype({"camera_id": str, "file": str, "box_idx": "int64", "track_id": "int64"})
        tmp = out.with_suffix(".tmp")
        res.to_parquet(tmp, index=False)
        tmp.replace(out)
        meta.write_text(sig, encoding="utf-8")
        done[cam] = (len(res), int(res["parked"].sum()))
        print(f"[parked] camera {cam}: {len(res)} boxes, parked {res['parked'].mean():.1%} ({time.time() - t0:.1f}s)", flush=True)
    print(f"[parked] {len(done)} cameras in {time.time() - start:.0f}s")
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    run(a.cameras, a.force, a.max_seconds)
