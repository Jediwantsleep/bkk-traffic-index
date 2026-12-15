"""ระยะ 6.4: ตัวเก็บภาพ bmatraffic (ไม่ต่อเน็ต: แทน requests.Session ด้วยตัวปลอม)"""
import pandas as pd
import pytest

from bkk_traffic.scrape import bmatraffic as bm


class FakeResp:
    def __init__(self, content, ctype="image/jpeg"):
        self.content, self.headers = content, {"content-type": ctype}

    def raise_for_status(self):
        pass


class FakeSession:
    images = {}                              # camera_id → bytes
    calls = []

    def __init__(self):
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        FakeSession.calls.append((url.rsplit("/", 1)[-1], params))
        if url.endswith(("PlayVideo.aspx", "index.aspx")):
            return FakeResp(b"<html>", "text/html")
        img = FakeSession.images[params["image"]]
        if isinstance(img, Exception):
            raise img
        return FakeResp(img)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import requests
    info = pd.DataFrame({"camera_id": ["1", "2", "3", "4"], "location": ["แยก ก", "แยก ข", "c", "d"],
                         "location_detail": ["รถมาจาก/x", "y", "z", "w"]})
    monkeypatch.setattr(bm, "cameras", lambda only=None: info if not only else info[info.camera_id.isin(only)])
    monkeypatch.setattr(requests, "Session", FakeSession)
    FakeSession.calls = []
    return tmp_path


def test_run_once_statuses_and_files(setup):
    big = b"\xff\xd8" + b"x" * 5000
    FakeSession.images = {"1": big, "2": b"\xff\xd8tiny", "3": TimeoutError("t"), "4": big + b"4"}
    d = bm.run_once(out=setup, delay=0, all_day=True).set_index("camera_id")
    assert d.loc["1", "status"] == "ok" and d.loc["2", "status"] == "placeholder"
    assert d.loc["3", "status"].startswith("error") and d.loc["4", "status"] == "ok"
    f = list((setup / "1").glob("*.jpg"))
    assert len(f) == 1 and f[0].name.startswith("1_แยก-ก_รถมาจาก-x_")      # ช่องว่าง/ทับ → "-" ไม่ให้ชื่อไฟล์พัง
    # PlayVideo (เปิด session) ต้องมาก่อน show ทุกกล้อง
    seq = [c[0] for c in FakeSession.calls]
    assert seq[:3] == ["index.aspx", "PlayVideo.aspx", "show.aspx"]


def test_same_image_not_saved_twice(setup):
    big = b"\xff\xd8" + b"y" * 5000
    FakeSession.images = {"1": big, "2": big, "3": big, "4": big}
    bm.run_once(["1"], out=setup, delay=0, all_day=True)
    d = bm.run_once(["1"], out=setup, delay=0, all_day=True)
    assert d["status"].tolist() == ["same"]                    # กล้องค้าง → ไม่บันทึกซ้ำ
    assert len(list((setup / "1").glob("*.jpg"))) == 1
    assert len(pd.read_csv(setup / "collect_log.csv")) == 2


def test_name_matches_inventory_regex(setup):
    from bkk_traffic.ingest.inventory import NAME_RE
    FakeSession.images = {"1": b"\xff\xd8" + b"z" * 5000}
    bm.run_once(["1"], out=setup, delay=0, all_day=True)
    name = next((setup / "1").glob("*.jpg")).name
    assert NAME_RE.match(name)
