"""ทดสอบ scrape/districts.assign ด้วยขอบเขตสังเคราะห์ (ไม่ต้องต่อเน็ต)"""
import json

import pandas as pd

from bkk_traffic.scrape import districts


def test_assign_within_nearest_and_outside(tmp_path):
    sq = lambda x0, y0: {"type": "Polygon", "coordinates": [[[x0, y0], [x0 + 1, y0], [x0 + 1, y0 + 1], [x0, y0 + 1], [x0, y0]]]}
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"district_en": "Dusit", "district_th": "ดุสิต", "zone": "กรุงเทพกลาง"}, "geometry": sq(0, 0)},
        {"type": "Feature", "properties": {"district_en": "Bang Rak", "district_th": "บางรัก", "zone": "กรุงเทพใต้"}, "geometry": sq(2, 0)}]}
    p = tmp_path / "d.geojson"
    p.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    info = pd.DataFrame({"camera_id": [1, 2, 3, 4], "longitude": [0.5, 2.5, 1.005, 5.0], "latitude": [0.5, 0.5, 0.5, 5.0]})
    m = districts.assign(info, p, max_km=1.0).set_index("camera_id")
    assert m.loc["1", "district_th"] == "ดุสิต" and m.loc["1", "match"] == "within"
    assert m.loc["2", "zone"] == "กรุงเทพใต้"
    assert m.loc["3", "district_th"] == "ดุสิต" and m.loc["3", "match"] == "nearest"   # ห่างขอบ ~0.5 กม.
    assert pd.isna(m.loc["4", "district_th"])                                        # ไกลเกิน → นอกกรุงเทพฯ


def test_all_50_districts_have_thai_name_and_zone():
    assert len(districts.TH_NAME) == 50 and len(districts.GROUPS) == 6
