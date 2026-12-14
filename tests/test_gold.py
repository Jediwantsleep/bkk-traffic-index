"""ทดสอบ silver → gold ด้วยข้อมูลสังเคราะห์ (ไม่ต้องมีภาพจริง)

    pytest -q
"""
import copy

import pandas as pd
import pytest

from bkk_traffic import config
from bkk_traffic.index import gold
from bkk_traffic.quality import checks

DATES = ["2026-08-25", "2026-08-26", "2026-08-27"]


def make_cfg():
    cfg = copy.deepcopy(config.load())
    cfg["detector"]["tag"] = "test_640"
    cfg["schedule"].update(first_hour=8, last_hour=9)
    cfg["index"].update(reference_dates=DATES[:2], min_images_hour=2, min_ref_days=2, min_baseline=0.5)
    return cfg


def write_silver(root, n_car_day3=4):
    """2 กล้อง × 3 วัน × ชั่วโมง 8–9 × 6 ภาพ · กล้อง B วันที่ 27 ชั่วโมง 8 ภาพเสียหมด"""
    q, imgs, boxes = [], [], []
    for cam in ("A", "B"):
        for d in DATES:
            for h in (8, 9):
                for m in range(0, 60, 10):
                    ts = pd.Timestamp(f"{d} {h:02d}:{m:02d}:00", tz="Asia/Bangkok")
                    f = f"{cam}_{d}_{h}{m:02d}.jpg"
                    usable = not (cam == "B" and d == DATES[2] and h == 8)
                    q.append(dict(camera_id=cam, file=f, ts=ts, date=ts.date(), hour=h, phase="day", sun_elev=30.0,
                                  width=352, height=288, usable=usable))
                    if not usable:
                        continue
                    imgs.append(dict(camera_id=cam, file=f, ts=ts, n_boxes=0))
                    n_car = n_car_day3 if d == DATES[2] else 2
                    for _ in range(n_car):
                        boxes.append(dict(camera_id=cam, file=f, cls="car", conf=0.9, x1=1, y1=1, x2=20, y2=20))
                    boxes.append(dict(camera_id=cam, file=f, cls="truck", conf=0.10, x1=1, y1=1, x2=20, y2=20))  # ต่ำกว่า threshold
                    boxes.append(dict(camera_id=cam, file=f, cls="motorcycle", conf=0.5, x1=1, y1=1, x2=9, y2=9))
    silver = root / "silver"
    det = silver / "detections" / "test_640"
    det.mkdir(parents=True)
    q = pd.DataFrame(q)
    q["phase"] = q["phase"].astype("category")
    q.to_parquet(silver / "quality.parquet", index=False)
    for cam in ("A", "B"):
        pd.DataFrame([r for r in imgs if r["camera_id"] == cam]).to_parquet(det / f"images_camera_{cam}.parquet")
        pd.DataFrame([r for r in boxes if r["camera_id"] == cam]).to_parquet(det / f"boxes_camera_{cam}.parquet")
    raw = root / "raw"
    raw.mkdir()
    pd.DataFrame({"camera_id": ["A", "B"], "latitude": [13.7, 13.8], "longitude": [100.5, 100.6]}).to_csv(
        raw / "cctv_info.csv", index=False)
    return silver, raw


@pytest.fixture
def built(tmp_path):
    cfg = make_cfg()
    silver, raw = write_silver(tmp_path)
    g = tmp_path / "gold"
    gold.run(cfg, silver, g, tmp_path / "no_roi")
    return cfg, silver, raw, g


def test_counts_threshold_and_null(built):
    _, _, _, g = built
    ic = pd.read_parquet(g / "image_counts.parquet")
    ok = ic[ic["detected"]]
    assert (ok["n_car"] >= 2).all() and (ok["n_truck"] == 0).all()  # truck conf 0.10 < 0.25 ไม่ถูกนับ
    assert (ok["n_motorcycle"] == 1).all()
    bad = ic[~ic["usable"]]
    assert len(bad) == 6 and bad["n_4wheel"].isna().all()  # ภาพเสีย = NULL ไม่ใช่ 0


def test_hourly_grid_and_coverage(built):
    _, _, _, g = built
    h = pd.read_parquet(g / "hourly.parquet")
    assert len(h) == 2 * 3 * 2
    miss = h[(h.camera_id == "B") & (h.date.astype(str) == DATES[2]) & (h.hour == 8)].iloc[0]
    assert miss.n_images == 6 and miss.n_detected == 0 and miss.coverage == 0 and pd.isna(miss.mean_4wheel)


def test_index_point_in_time(tmp_path):
    """เปลี่ยนข้อมูลวันนอกช่วงอ้างอิง → ค่าฐานต้องไม่เปลี่ยน แต่ดัชนีวันนั้นเปลี่ยน"""
    cfg = make_cfg()
    res = {}
    for n in (4, 8):
        root = tmp_path / str(n)
        root.mkdir()
        silver, _ = write_silver(root, n_car_day3=n)
        gold.run(cfg, silver, root / "gold", root / "no_roi")
        res[n] = (pd.read_parquet(root / "gold" / "baseline.parquet"), pd.read_parquet(root / "gold" / "index_hourly.parquet"))
    pd.testing.assert_frame_equal(res[4][0], res[8][0])
    i4 = res[4][1].set_index(["camera_id", "date", "hour"])["idx_4wheel"]
    i8 = res[8][1].set_index(["camera_id", "date", "hour"])["idx_4wheel"]
    a = ("A", pd.Timestamp(DATES[2]).date(), 8)
    assert i4[a] == pytest.approx(200) and i8[a] == pytest.approx(400)  # 4/2 และ 8/2 × 100
    assert pd.isna(i4[("B", pd.Timestamp(DATES[2]).date(), 8)])  # ชั่วโมงที่ภาพเสียหมด ไม่มีดัชนี


def test_checks_pass(built, tmp_path):
    cfg, silver, raw, g = built
    res = checks.main(cfg, out=tmp_path / "checks.md", silver=silver, gold=g, raw=raw, roi_dir=tmp_path / "no_roi")
    assert not [c for c in res if not c.passed and c.level == "error"]


def test_checks_catch_duplicates(built, tmp_path):
    cfg, silver, raw, g = built
    q = pd.read_parquet(silver / "quality.parquet")
    pd.concat([q, q.head(1)]).to_parquet(silver / "quality.parquet", index=False)
    with pytest.raises(checks.ChecksFailed):
        checks.main(cfg, out=tmp_path / "checks.md", silver=silver, gold=g, raw=raw, roi_dir=tmp_path / "no_roi")
