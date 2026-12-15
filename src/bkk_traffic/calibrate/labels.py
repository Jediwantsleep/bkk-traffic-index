"""ระยะ 4: หน้าติดป้ายมือ + เก็บป้าย

ป้าย = จุด 1 จุดต่อรถ 1 คัน ที่ "จุดกลางขอบล่าง" (ล้อแตะพื้น ตรงกับจุดที่ ROI ใช้) + ประเภท + จอด/ไม่จอด
  ประเภท: car (เก๋ง กระบะ SUV ตู้ แท็กซี่) · big (รถเมล์ รถบรรทุก) · moto (มอไซค์ + ตุ๊กตุ๊ก)
  ต่อภาพ: road = dry/wet, bad = ภาพนับไม่ได้, sec = วินาทีที่ใช้ติดป้าย
ใช้จุดแทนกรอบ เพราะเร็วกว่ามาก (แตะครั้งเดียว) แต่ยังจับคู่กับกรอบ YOLO ได้ทีละคัน
(จุดอยู่ในกรอบไหม) → ได้ทั้ง recall/precision รายคัน และความคลาดเคลื่อนของจำนวน

labels/labels_v1.json (อยู่ใน git, ไม่มีภาพ): {"<file>": {camera_id, points: [[x, y, cls, parked], ...], road, bad, done, sec, at}}
labels/labels_v2.json = v1 + จุดที่ตรวจซ้ำเพิ่ม (points มีช่องที่ 5 added) ← ใช้วัดผล (ดู calibrate/recheck.py)

    python -m bkk_traffic.calibrate.labels tool                 # → data/label_tool.html (ฝังภาพ ห้าม commit)
    python -m bkk_traffic.calibrate.labels import labels.json   # รวมป้ายที่ดาวน์โหลดจากหน้าติดป้าย
    python -m bkk_traffic.calibrate.labels status
"""
import argparse
import base64
import json
from pathlib import Path

import pandas as pd

from bkk_traffic.calibrate import sample as sample_mod
from bkk_traffic.detect import roi as roi_mod
from bkk_traffic.paths import DATA, LABELS, RAW

LABEL_FILE_V1 = LABELS / "labels_v1.json"  # ป้ายรอบแรก (ข้ามรถไกล) · import จากหน้าติดป้ายเขียนที่นี่
LABEL_FILE = LABELS / "labels_v2.json"     # 15 ธ.ค.: v1 + รถที่ตกหล่นจากการตรวจซ้ำ (calibrate/recheck.py) ใช้ในการวัดผลทั้งหมด
CLS = ("car", "big", "moto")


def tool(out: Path = DATA / "label_tool.html", raw: Path = RAW) -> Path:
    s = sample_mod.load()
    items = []
    for r in s.itertuples():
        roi = roi_mod.load(r.camera_id) or {}
        b64 = base64.b64encode((raw / "cctv_images" / r.camera_id / r.file).read_bytes()).decode()
        items.append({"o": int(r.order), "cam": r.camera_id, "file": r.file, "split": r.split, "phase": r.phase,
                      "img": "data:image/jpeg;base64," + b64, "roi": roi.get("polygons", [])})
    tpl = Path(__file__).with_name("label_tool.html").read_text(encoding="utf-8")
    out.write_text(tpl.replace("/*__DATA__*/[]", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    return out


def load(path: Path = LABEL_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(labels: dict, path: Path = LABEL_FILE) -> None:
    # ภาพละบรรทัด อ่าน diff ใน git ง่าย
    keys = sorted(labels)
    lines = [f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(labels[k], ensure_ascii=False)}" for k in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


def import_file(src: Path, path: Path = LABEL_FILE_V1) -> tuple[int, int]:
    """รวมป้ายจากหน้าติดป้าย: เก็บเฉพาะภาพที่กด "เสร็จ" แล้ว · ภาพที่ติดทีหลัง (at ใหม่กว่า) ชนะ"""
    inp = json.loads(Path(src).read_text(encoding="utf-8"))
    inp = inp.get("labels", inp)
    files = set(sample_mod.load()["file"])
    cur = load(path)
    n_new = 0
    for f, v in inp.items():
        if f not in files or not v.get("done"):
            continue
        bad_cls = {p[2] for p in v["points"]} - set(CLS)
        if bad_cls:
            raise ValueError(f"{f}: ประเภทไม่รู้จัก {bad_cls}")
        if f not in cur or v.get("at", "") > cur[f].get("at", ""):
            n_new += f not in cur
            cur[f] = v
    save(cur, path)
    return n_new, len(cur)


def table(path: Path = LABEL_FILE) -> pd.DataFrame:
    """ตัวอย่างทั้งหมด + คอลัมน์ป้าย (ภาพที่ยังไม่ติด labeled = False)"""
    s = sample_mod.load()
    lab = load(path)
    rows = []
    for f in s["file"]:
        v = lab.get(f)
        if not v:
            rows.append({"file": f, "labeled": False})
            continue
        pts = v["points"]
        row = {"file": f, "labeled": True, "bad": bool(v.get("bad")), "road": v.get("road"), "sec": v.get("sec")}
        for c in CLS:
            row[f"t_{c}"] = sum(p[2] == c for p in pts)
            row[f"t_{c}_parked"] = sum(p[2] == c and bool(p[3]) for p in pts)
        rows.append(row)
    return s.merge(pd.DataFrame(rows), on="file")


def points(path: Path = LABEL_FILE) -> pd.DataFrame:
    """จุดป้ายรายคัน: camera_id, file, pt (ลำดับ), x, y, cls, parked"""
    rows = [{"camera_id": v["camera_id"], "file": f, "pt": i, "x": p[0], "y": p[1], "cls": p[2], "parked": bool(p[3])}
            for f, v in load(path).items() if not v.get("bad") for i, p in enumerate(v["points"])]
    cols = ["camera_id", "file", "pt", "x", "y", "cls", "parked"]
    return pd.DataFrame(rows, columns=cols)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tool", "import", "status"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.cmd == "tool":
        print(tool())
    elif a.cmd == "import":
        new, total = import_file(Path(a.path))
        print(f"เพิ่ม {new} ภาพ รวม {total} ภาพใน {LABEL_FILE_V1} (สร้าง v2 ใหม่ด้วย recheck import)")
    else:
        t = table()
        print(t.pivot_table(index="phase", columns="split", values="labeled", aggfunc="sum"))
        print(f"ติดแล้ว {int(t['labeled'].sum())}/{len(t)} · เวลาเฉลี่ย {t['sec'].mean():.0f} วินาที/ภาพ")
