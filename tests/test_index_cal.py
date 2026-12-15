"""ทดสอบ index/calibrated.py (ระยะ 5) ด้วยข้อมูลสังเคราะห์ระดับภาพ

    pytest -q tests/test_index_cal.py
"""
import copy
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from bkk_traffic import config
from bkk_traffic.index import calibrated as cal

DATES = [dt.date(2026, 8, 25), dt.date(2026, 8, 26), dt.date(2026, 8, 27)]
K = {"day": 1.0, "twilight": 1.5, "night": 2.0}


def make_cfg(min_city=2):
    cfg = copy.deepcopy(config.load())
    cfg["schedule"].update(first_hour=8, last_hour=9)
    cfg["index"].update(reference_dates=[str(d) for d in DATES[:2]], min_images_hour=2, min_ref_days=2,
                        min_baseline=0.5, min_city_cameras=min_city, min_hours_day=2)
    return cfg


def make_images(n_day3=4, phase9="night"):
    """2 กล้อง × 3 วัน × ชม. 8–9 × 6 ภาพ · ชม. 8 = day, ชม. 9 = phase9 · วันอ้างอิงรถ 2 คัน/ภาพ"""
    rows = []
    for cam in ("A", "B"):
        for d in DATES:
            for h in (8, 9):
                for m in range(6):
                    n = n_day3 if d == DATES[2] else 2
                    rows.append(dict(camera_id=cam, file=f"{cam}{d}{h}{m}", date=d, hour=h,
                                     phase="day" if h == 8 else phase9, n_4wheel=float(n), n_4wheel_raw=float(n + 1)))
    return pd.DataFrame(rows)


def test_apply_k_by_phase_and_null():
    img = make_images().head(3).copy()
    img.loc[0, "phase"], img.loc[1, "phase"], img.loc[2, "n_4wheel"] = "twilight", "night", np.nan
    out = cal.apply_k(img, K)
    assert out.iloc[0] == 2 * 1.5 and out.iloc[1] == 2 * 2.0 and np.isnan(out.iloc[2])


def test_missing_phase_raises():
    with pytest.raises(ValueError):
        cal.apply_k(make_images(), {"day": 1.0})


def test_baseline_point_in_time():
    """เปลี่ยนข้อมูลวันนอกช่วงอ้างอิง → ค่าฐานต้องไม่เปลี่ยน"""
    cfg = make_cfg()
    b1 = cal.baseline(cal.hourly(make_images(n_day3=4), K, cfg), cfg)
    b2 = cal.baseline(cal.hourly(make_images(n_day3=40), K, cfg), cfg)
    pd.testing.assert_frame_equal(b1, b2)


def test_uniform_k_cancels_in_index():
    """k เท่ากันทุกแสง → ดัชนีไม่เปลี่ยน (คูณทั้งเศษและส่วน) · ระดับ คัน/ภาพ เปลี่ยน"""
    cfg = make_cfg()
    img = make_images()
    t1 = cal.build(img, cfg, {"day": 1.0, "twilight": 1.0, "night": 1.0})
    t2 = cal.build(img, cfg, {"day": 1.3, "twilight": 1.3, "night": 1.3})
    np.testing.assert_allclose(t1["index_city_daily"]["idx"], t2["index_city_daily"]["idx"])
    assert t2["hourly_cal"]["mean_4wheel_cal"].sum() == pytest.approx(1.3 * t1["hourly_cal"]["mean_4wheel_cal"].sum())


def test_city_daily_value_and_reportable():
    """วันที่ 27 รถ 4 คัน/ภาพ ฐาน 2 → ดัชนี 200 · ต้องมีกล้อง >= min_city_cameras"""
    d = cal.build(make_images(n_day3=4), make_cfg(min_city=2), K)["index_city_daily"].set_index("date")
    assert d.loc[DATES[2], "idx"] == pytest.approx(200)
    assert d.loc[DATES[0], "idx"] == pytest.approx(100)
    assert d["reportable"].all()
    d3 = cal.build(make_images(), make_cfg(min_city=3), K)["index_city_daily"]
    assert not d3["reportable"].any()


def test_low_coverage_hour_not_used():
    """ชั่วโมงที่ภาพ < min_images_hour ไม่ใช้คิดดัชนี"""
    cfg = make_cfg()
    img = make_images()
    img = img[~((img["camera_id"] == "A") & (img["date"] == DATES[2]) & (img["hour"] == 8) &
                (img["file"].str[-1].astype(int) > 0))]  # เหลือ 1 ภาพ
    ixh = cal.index_hourly(cal.hourly(img, K, cfg), cfg)
    row = ixh[(ixh["camera_id"] == "A") & (ixh["date"] == DATES[2]) & (ixh["hour"] == 8)].iloc[0]
    assert not row["valid"] and np.isnan(row["idx"])
