"""ระยะ 6: ตัวดึง/แปลงข้อมูลภายนอก (ไม่ต่อเน็ต ใช้ข้อมูลสังเคราะห์)"""
import json

import numpy as np
import pandas as pd

from bkk_traffic.index import external as ext
from bkk_traffic.scrape import poi, traffy, weather


def test_weather_precip_shift(tmp_path):
    """precip ของแถว HH = ฝนช่วง HH:00–HH+1:00 (ค่าที่ API รายงานตอน HH+1:00)"""
    times = [f"2026-08-25T{h:02d}:00" for h in range(4)]
    raw = [{"latitude": 13.7, "longitude": 100.5, "camera_id": "1",
            "hourly": {"time": times, "precipitation": [0, 5, 0, 2], "temperature_2m": [27] * 4,
                       "cloud_cover": [90] * 4}}]
    p = tmp_path / "raw.json"
    p.write_text(json.dumps(raw))
    t = weather.to_table(p)
    assert t["hour"].tolist() == [0, 1, 2]          # ชั่วโมงสุดท้ายไม่มีค่าถัดไป → ตัด
    assert t["precip_mm"].tolist() == [5, 0, 2]


def test_rain_cat_bins():
    assert ext.rain_cat(pd.Series([0, 0.1, 0.5, 1.0, 3])).astype(str).tolist() == \
        ["dry", "dry", "light", "light", "heavy"]


def _info():
    return pd.DataFrame({"camera_id": ["1", "2"], "latitude": [13.75, 13.80], "longitude": [100.50, 100.55]})


def test_traffy_classify_and_aggregate():
    raw = pd.DataFrame({
        "ticket_id": list("abcd"),
        # 17:30 UTC วันที่ 24 = 00:30 เวลาไทยวันที่ 25 (ต้องนับ) · 17:10 UTC วันที่ 31 = วันที่ 1 ก.ย. (ไม่นับ)
        "timestamp": ["2026-08-24 17:30:00+00", "2026-08-25 03:00:00.123+00", "2026-08-31 17:10:00+00",
                      "2026-08-25 04:00:00+00"],
        "lon": [100.5001, 100.70, 100.50, 100.5501], "lat": [13.7501, 13.90, 13.75, 13.8003],
        "description": ["รถติดมาก น้ำท่วมขัง", "ทางเท้าพัง", "จอดรถ", "ถนนชำรุดเป็นหลุม"]})
    cam, city = traffy.aggregate(raw, _info())
    c = cam.set_index("camera_id")
    assert c.loc["1", "n_all"] == 1 and c.loc["1", "n_traffic"] == 1 and c.loc["1", "n_flood"] == 1
    assert c.loc["2", "n_road"] == 1
    assert city["n_all"].sum() == 3                   # เรื่อง c (1 ก.ย. เวลาไทย) ถูกตัด
    assert "2026-08-25T00" in set(city["date_hour"])


def test_traffy_gap_hours():
    c = pd.DataFrame({"date": ["d1"] * 3 + ["d2"] * 3 + ["d3"] * 3, "hour": [8, 9, 10] * 3,
                      "n_all": [80, 90, 70, 85, 2, 75, 90, 88, 72]})
    g = traffy.gap_hours(c)
    assert g.tolist() == [False, False, False, False, True, False, False, False, False]


def test_poi_features_counts_and_station():
    info = _info()
    lat0 = 13.75
    dlat = 300 / 110_574                                  # ~300 ม.
    places = pd.DataFrame({
        "id": list("abcde"), "name": list("abcde"),
        "lon": [100.50, 100.50, 100.50, 100.50, 100.55],
        "lat": [lat0 + dlat, lat0 - dlat, lat0 + 3 * dlat, lat0, 13.80],
        "top": ["food_and_drink", "shopping", "food_and_drink", "education", "shopping"],
        "basic": ["restaurant"] * 5, "confidence": [0.9, 0.9, 0.9, 0.2, 0.9], "status": [None] * 5})
    st = pd.DataFrame({"lat": [lat0 + dlat], "lon": [100.50], "name": ["S1"]})
    f = poi.features(info, places, st, radius_m=500).set_index("camera_id")
    assert f.loc["1", "poi_total"] == 2                   # ห่าง ~900 ม. ไม่นับ, confidence 0.2 ไม่นับ
    assert f.loc["1", "n_food_and_drink"] == 1 and f.loc["1", "n_shopping"] == 1
    assert abs(f.loc["1", "station_m"] - 300) < 5
    assert f.loc["2", "poi_total"] == 1
