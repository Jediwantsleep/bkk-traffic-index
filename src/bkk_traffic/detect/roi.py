"""ระยะ 3: ROI ถนนต่อกล้อง → config/roi/<camera_id>.json (อยู่ใน git, ไม่มีภาพ)

ROI = polygon ของพื้นผิวถนนที่รถวิ่ง (ไม่รวมลานจอด ฟุตบาท ตึก ตัวหนังสือที่ฝังบนภาพ)
gold นับเฉพาะกล่องที่ "จุดกลางขอบล่าง" (จุดที่ล้อแตะพื้น) อยู่ใน ROI

ไฟล์ ROI:
  {"camera_id": "112", "width": 352, "height": 288, "source": "auto" | "manual",
   "polygons": [[[x, y], ...], ...]}

คำสั่ง
  draft    ร่าง ROI อัตโนมัติจากตำแหน่งรถที่วิ่ง (ไม่ใช่รถจอด) ของทั้ง 7 วัน
           ไม่ทับไฟล์ที่ source = "manual" (แก้มือแล้ว)
  bg       สร้างภาพพื้นหลัง (median ของภาพกลางวัน) → data/silver/background/<id>.jpg
  editor   สร้าง data/roi_editor.html (ภาพพื้นหลังฝังในไฟล์ จึงอยู่ใน data/ ห้าม commit)
           เปิดในเบราว์เซอร์ แก้ polygon แล้วกด "ดาวน์โหลด" ได้ไฟล์ roi_edits.json
  import   รับ roi_edits.json จาก editor → เขียน config/roi/ (source = "manual")
  sheet    ภาพรวม ROI ทุกกล้องบนภาพพื้นหลัง → data/roi_sheet.jpg (ไว้ตรวจด้วยตา)

    python -m bkk_traffic.detect.roi bg
    python -m bkk_traffic.detect.roi draft
    python -m bkk_traffic.detect.roi editor
    python -m bkk_traffic.detect.roi import %USERPROFILE%\\Downloads\\roi_edits.json
"""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bkk_traffic import config
from bkk_traffic.paths import CONFIG, DATA, RAW, SILVER

ROI_DIR = CONFIG / "roi"
BG_DIR = SILVER / "background"
VEHICLES = ("car", "bus", "truck", "motorcycle")


# ---------- อ่าน/เขียน ----------
def load(cam: str, roi_dir: Path = ROI_DIR) -> dict | None:
    p = roi_dir / f"{cam}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(roi: dict, roi_dir: Path = ROI_DIR) -> Path:
    roi_dir.mkdir(parents=True, exist_ok=True)
    p = roi_dir / f"{roi['camera_id']}.json"
    polys = [[[int(round(x)), int(round(y))] for x, y in poly] for poly in roi["polygons"]]
    body = {k: roi[k] for k in ("camera_id", "width", "height", "source")} | {"polygons": polys}
    if roi.get("note"):
        body["note"] = roi["note"]
    # polygon ละบรรทัด อ่าน diff ใน git ง่าย
    lines = [json.dumps({k: v for k, v in body.items() if k != "polygons"}, ensure_ascii=False)[:-1] + ', "polygons": [']
    lines += [("  " + json.dumps(pg) + ("," if i < len(polys) - 1 else "")) for i, pg in enumerate(polys)]
    p.write_text("\n".join(lines) + "\n]}\n", encoding="utf-8", newline="\n")
    return p


def mask(roi: dict, cell: int = 1) -> np.ndarray:
    """mask ของ ROI ค่า 1 = ในถนน · cell > 1 = ย่อ โดยใช้ค่าที่จุดกลางของแต่ละช่อง cell×cell"""
    m = np.zeros((roi["height"], roi["width"]), np.uint8)
    for poly in roi["polygons"]:
        pts = np.asarray(poly, np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    if cell > 1:
        c = cell // 2
        m = np.pad(m, ((0, cell), (0, cell)), mode="edge")[c::cell, c::cell][:-(-roi["height"] // cell), :-(-roi["width"] // cell)]
    return m


def cells_table(cell: int, roi_dir: Path | None = ROI_DIR) -> pd.DataFrame:
    """ตาราง (camera_id, cx, cy) ของช่อง cell×cell ที่อยู่ใน ROI สำหรับ join ใน DuckDB (roi_dir=None → ตารางว่าง)"""
    parts = []
    for p in sorted(roi_dir.glob("*.json")) if roi_dir else []:
        roi = json.loads(p.read_text(encoding="utf-8"))
        ys, xs = np.nonzero(mask(roi, cell))
        parts.append(pd.DataFrame({"camera_id": roi["camera_id"], "cx": xs.astype("int32"), "cy": ys.astype("int32")}))
    if not parts:
        return pd.DataFrame({"camera_id": pd.Series(dtype=str), "cx": pd.Series(dtype="int32"), "cy": pd.Series(dtype="int32")})
    return pd.concat(parts, ignore_index=True)


# ---------- ร่างอัตโนมัติ ----------
def _main_size(q: pd.DataFrame) -> tuple[int, int]:
    w, h = q.groupby(["width", "height"]).size().idxmax()
    return int(w), int(h)


def draft_one(boxes: pd.DataFrame, w: int, h: int, min_conf: float = 0.25) -> list:
    """polygon จากความหนาแน่นของ "แถบล่าง" ของกล่องรถที่วิ่ง (ไม่ใช่รถจอด)

    แถบล่าง 35% ของกล่อง ≈ พื้นถนนใต้รถ · เกณฑ์ = 3% ของ percentile 99 (ตัดจุดที่รถผ่านนาน ๆ ครั้ง)
    ปิดรู (close) แล้วเก็บเฉพาะก้อนใหญ่ → convex hull ไม่ใช้ เพราะถนนมีเกาะกลาง/ทางแยก
    """
    b = boxes[boxes["cls"].isin(VEHICLES) & (boxes["conf"] >= min_conf) & ~boxes["parked"].fillna(False).astype(bool)]
    heat = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in b[["x1", "y1", "x2", "y2"]].to_numpy():
        top = y2 - 0.35 * (y2 - y1)
        heat[int(max(top, 0)):int(min(y2, h)), int(max(x1, 0)):int(min(x2, w))] += 1
    if heat.max() == 0:
        return []
    heat = cv2.GaussianBlur(heat, (0, 0), 3)
    thr = 0.03 * np.percentile(heat[heat > 0], 99)
    m = (heat >= thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in cnts if cv2.contourArea(c) >= 0.01 * w * h]
    return [cv2.approxPolyDP(c, 0.006 * (w + h), True)[:, 0, :].tolist() for c in big]


def draft(cameras: list[str] | None = None, overwrite_manual: bool = False, cfg: dict | None = None,
          silver: Path = SILVER, roi_dir: Path = ROI_DIR) -> dict:
    cfg = cfg or config.load()
    det = silver / "detections" / cfg["detector"]["tag"]
    q = pd.read_parquet(silver / "quality.parquet", columns=["camera_id", "width", "height", "usable"])
    q = q[q["usable"]]
    res = {}
    for img in sorted(det.glob("images_camera_*.parquet")):
        cam = img.stem.removeprefix("images_camera_")
        if cameras and cam not in cameras:
            continue
        old = load(cam, roi_dir)
        if old and old.get("source") == "manual" and not overwrite_manual:
            continue
        boxes = pd.read_parquet(det / f"boxes_camera_{cam}.parquet")
        boxes["box_idx"] = np.arange(len(boxes))
        pk = det / f"parked_camera_{cam}.parquet"
        if pk.exists():
            boxes = boxes.merge(pd.read_parquet(pk, columns=["box_idx", "parked"]), on="box_idx", how="left")
        else:
            boxes["parked"] = False
        w, h = _main_size(q[q["camera_id"] == cam])
        polys = draft_one(boxes, w, h)
        save({"camera_id": cam, "width": w, "height": h, "source": "auto", "polygons": polys}, roi_dir)
        res[cam] = len(polys)
    return res


# ---------- ภาพพื้นหลัง ----------
def backgrounds(cameras: list[str] | None = None, force: bool = False, silver: Path = SILVER, raw: Path = RAW) -> int:
    """median ของภาพกลางวัน (10:00–15:00) ทุก ๆ 3 ภาพ → รถที่วิ่งหายไป เหลือถนน + รถจอดนาน"""
    q = pd.read_parquet(silver / "quality.parquet", columns=["camera_id", "file", "hour", "phase", "usable", "width", "height"])
    q = q[q["usable"] & q["hour"].between(10, 14)]
    BG_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for cam, g in q.groupby("camera_id"):
        out = BG_DIR / f"{cam}.jpg"
        if (cameras and cam not in cameras) or (out.exists() and not force):
            continue
        w, h = _main_size(g)
        files = g[(g["width"] == w) & (g["height"] == h)]["file"].sort_values().iloc[::3]
        ims = [im for f in files if (im := cv2.imread(str(raw / "cctv_images" / cam / f))) is not None and im.shape[:2] == (h, w)]
        if ims:
            cv2.imwrite(str(out), np.median(np.stack(ims), axis=0).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
            n += 1
    return n


def _draw(img: np.ndarray, roi: dict | None) -> np.ndarray:
    out = img.copy()
    if roi:
        m = mask(roi).astype(bool)
        if m.shape == out.shape[:2]:
            out[m] = (0.6 * out[m] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
        for poly in roi["polygons"]:
            cv2.polylines(out, [np.asarray(poly, np.int32)], True, (0, 255, 255), 1)
    return out


def sheet(out: Path = DATA / "roi_sheet.jpg", cols: int = 10, cameras: list[str] | None = None) -> Path:
    tiles = []
    for bg in sorted(BG_DIR.glob("*.jpg"), key=lambda p: (len(p.stem), p.stem)):
        cam = bg.stem
        if cameras and cam not in cameras:
            continue
        roi = load(cam)
        t = cv2.resize(_draw(cv2.imread(str(bg)), roi), (352, 288))
        tag = f"{cam} {'M' if roi and roi['source'] == 'manual' else 'A' if roi else '-'}"
        cv2.rectangle(t, (0, 0), (110, 22), (0, 0, 0), -1)
        cv2.putText(t, tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


# ---------- editor ----------
def editor(out: Path = DATA / "roi_editor.html") -> Path:
    cams = []
    for bg in sorted(BG_DIR.glob("*.jpg"), key=lambda p: (len(p.stem), p.stem)):
        roi = load(bg.stem) or {}
        cams.append({"id": bg.stem, "img": "data:image/jpeg;base64," + base64.b64encode(bg.read_bytes()).decode(),
                     "polygons": roi.get("polygons", []), "source": roi.get("source", "none")})
    tpl = (Path(__file__).with_name("roi_editor.html")).read_text(encoding="utf-8")
    out.write_text(tpl.replace("/*__DATA__*/[]", json.dumps(cams)), encoding="utf-8")
    return out


def import_edits(path: Path, roi_dir: Path = ROI_DIR) -> list[str]:
    edits = json.loads(Path(path).read_text(encoding="utf-8"))
    done = []
    for cam, polys in edits.items():
        old = load(cam, roi_dir)
        if old is None:
            raise ValueError(f"กล้อง {cam} ยังไม่มีไฟล์ ROI (รัน draft ก่อน จะได้รู้ขนาดภาพ)")
        save(old | {"polygons": polys, "source": "manual"}, roi_dir)
        done.append(cam)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "bg", "editor", "import", "sheet"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--force", action="store_true", help="draft: ทับ ROI ที่แก้มือแล้ว · bg: สร้างภาพใหม่")
    a = ap.parse_args()
    if a.cmd == "draft":
        print(draft(a.cameras, a.force))
    elif a.cmd == "bg":
        print(backgrounds(a.cameras, a.force), "backgrounds →", BG_DIR)
    elif a.cmd == "editor":
        print(editor())
    elif a.cmd == "import":
        print(import_edits(Path(a.path)))
    else:
        print(sheet(cameras=a.cameras))
