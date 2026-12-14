"""ทดสอบตัวกรอง ROI ถนน + รถจอด ด้วยข้อมูลสังเคราะห์

    pytest -q
"""
import numpy as np
import pandas as pd

from bkk_traffic.detect import parked, roi
from bkk_traffic.index import gold
from test_gold import make_cfg, write_silver

P = dict(track_min_conf=0.15, link_iou=0.6, link_max_diff=10.0, max_back=2, max_gap_min=25, parked_min_minutes=20)


def _frames(n):
    ts = pd.date_range("2026-08-25 08:00", periods=n, freq="10min", tz="Asia/Bangkok")
    return pd.DataFrame({"file": [f"f{i}.jpg" for i in range(n)], "ts": ts})


def test_parked_same_car_vs_queue():
    """รถคันเดิมจอด 4 ภาพ = จอด · ตำแหน่งเดิมแต่คนละคัน (สีต่าง) = ไม่จอด · หายไป 1 ภาพยังต่อสายได้"""
    fr = _frames(5)
    rows = []
    for i, f in enumerate(fr["file"]):
        if i != 2:  # ภาพที่ 3 detector พลาด
            rows.append(dict(file=f, cls="car", conf=0.9, x1=10, y1=10, x2=50, y2=40))  # จอดตลอด
        rows.append(dict(file=f, cls="car", conf=0.9, x1=100, y1=10, x2=140, y2=40))  # คิวรถ คันใหม่ทุกภาพ
    boxes = pd.DataFrame(rows)
    boxes.insert(0, "box_idx", np.arange(len(boxes)))

    def read_lab(f):
        i = int(f[1:-4])
        im = np.full((60, 160, 3), 128, np.uint8)
        im[10:40, 10:50] = (200, 100, 100)          # สีเดิมทุกภาพ
        im[10:40, 100:140] = (40 * i + 20, 150, 90)  # สีเปลี่ยนทุกภาพ
        return im

    out = parked.track_camera(boxes, fr, read_lab, P).merge(boxes[["box_idx", "x1"]], on="box_idx")
    assert out[out.x1 == 10]["parked"].all() and (out[out.x1 == 10]["track_minutes"] == 40).all()
    assert not out[out.x1 == 100]["parked"].any()


def test_roi_mask_and_cells(tmp_path):
    r = {"camera_id": "A", "width": 40, "height": 20, "source": "auto", "polygons": [[[0, 0], [19, 0], [19, 19], [0, 19]]]}
    roi.save(r, tmp_path)
    assert roi.load("A", tmp_path)["polygons"] == r["polygons"]
    m = roi.mask(r)
    assert m[:, :20].all() and not m[:, 21:].any()
    c = roi.cells_table(4, tmp_path)
    assert set(c["cx"]) == set(range(5)) and set(c["cy"]) == set(range(5)) and len(c) == 25


def test_gold_filters(tmp_path):
    """กล่อง car (1,1)-(20,20) อยู่ใน ROI ซ้าย · ย้าย ROI ไปขวา → ไม่นับ · ธงจอด → ไม่นับ"""
    cfg = make_cfg()
    silver, _ = write_silver(tmp_path)
    rd = tmp_path / "roi"
    for cam in ("A", "B"):
        roi.save({"camera_id": cam, "width": 352, "height": 288, "source": "auto",
                  "polygons": [[[0, 0], [100, 0], [100, 100], [0, 100]]]}, rd)
    g1 = tmp_path / "g1"
    gold.run(cfg, silver, g1, rd)
    ic = pd.read_parquet(g1 / "image_counts.parquet").query("detected")
    assert (ic["n_4wheel"] == ic["n_4wheel_raw"]).all() and (ic["n_4wheel_offroi"] == 0).all()

    # กล้อง A: ROI ไปอยู่ขวา → รถของ A อยู่นอก ROI ทั้งหมด
    roi.save({"camera_id": "A", "width": 352, "height": 288, "source": "manual",
              "polygons": [[[200, 0], [352, 0], [352, 288], [200, 288]]]}, rd)
    # กล้อง B: car คันแรกของทุกภาพเป็นรถจอด
    det = silver / "detections" / cfg["detector"]["tag"]
    b = pd.read_parquet(det / "boxes_camera_B.parquet")
    b["box_idx"] = np.arange(len(b))
    first = b[b.cls == "car"].groupby("file").head(1)
    pd.DataFrame({"camera_id": "B", "file": b["file"], "box_idx": b["box_idx"], "track_id": 0, "track_frames": 1,
                  "track_minutes": 0.0, "parked": b["box_idx"].isin(first["box_idx"]),
                  "link_iou": np.nan, "link_diff": np.nan}).to_parquet(det / "parked_camera_B.parquet")
    g2 = tmp_path / "g2"
    gold.run(cfg, silver, g2, rd)
    ic = pd.read_parquet(g2 / "image_counts.parquet").query("detected").set_index("camera_id")
    a, bb = ic.loc["A"], ic.loc["B"]
    assert (a["n_4wheel"] == 0).all() and (a["n_4wheel_offroi"] == a["n_4wheel_raw"]).all()
    assert (bb["n_4wheel"] == bb["n_4wheel_raw"] - 1).all() and (bb["n_4wheel_parked"] == 1).all()

    # ปิดตัวกรอง → กลับเป็นนับทั้งหมด
    cfg["filters"].update(use_roi=False, drop_parked=False)
    g3 = tmp_path / "g3"
    gold.run(cfg, silver, g3, rd)
    ic = pd.read_parquet(g3 / "image_counts.parquet").query("detected")
    assert (ic["n_4wheel"] == ic["n_4wheel_raw"]).all()
