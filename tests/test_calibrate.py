"""ทดสอบระยะ 4: การจับคู่จุดกับกรอบ, ค่าถ่วงน้ำหนัก, ตัวคูณปรับ

    pytest -q
"""
import numpy as np
import pandas as pd

from bkk_traffic.calibrate import evaluate as ev
from bkk_traffic.calibrate import sample


def _boxes(rows):
    return pd.DataFrame(rows, columns=["conf", "x1", "y1", "x2", "y2"])


def _pts(rows):
    return pd.DataFrame(rows, columns=["x", "y"])


def test_match_one_point_per_box():
    """จุดที่ล้อ (ต่ำกว่าขอบล่างนิดหน่อย) จับได้ · กรอบซ้อนสองกรอบแย่งจุดเดียว → กรอบ conf สูงได้ อีกกรอบเป็น FP"""
    b = _boxes([[0.9, 10, 10, 50, 40], [0.4, 12, 12, 52, 42], [0.8, 100, 10, 140, 40]])
    p = _pts([[30, 41.5], [200, 30]])
    pair = ev.match_image(b, p)
    assert list(pair) == [0, -1, -1]


def test_match_nearest_bottom_center():
    """กรอบใหญ่ครอบสองจุด → เลือกจุดที่ใกล้กลางขอบล่างกว่า แล้วกรอบเล็กได้อีกจุด"""
    b = _boxes([[0.9, 0, 0, 100, 50], [0.5, 60, 20, 90, 45]])
    p = _pts([[75, 46], [50, 50]])
    assert list(ev.match_image(b, p)) == [1, 0]


def _df(T, P, w, cam, phase="day"):
    n = len(T)
    return pd.DataFrame({"T": T, "P": P, "weight": w, "camera_id": cam, "phase": phase,
                         "tp": np.minimum(T, P), "fp": np.maximum(np.subtract(P, T), 0), "fn": np.maximum(np.subtract(T, P), 0)})


def test_summarize_weighted():
    """ภาพที่ weight มากกว่ามีผลมากกว่า: bias = Σw·P / Σw·T"""
    d = _df([10, 2], [5, 2], [1, 3], ["a", "b"])
    s = ev.summarize(d).iloc[0]
    assert np.isclose(s["bias_ratio"], (5 + 6) / (10 + 6))
    assert np.isclose(s["MAE"], (5 * 1 + 0) / 4)


def test_factor_and_bootstrap_ci():
    """detector นับได้ครึ่งเดียวทุกกล้อง → k = 2 และ CI แคบ"""
    rng = np.random.default_rng(0)
    T = rng.integers(2, 20, 60)
    d = _df(T, T / 2, 1.0, np.repeat(list("abcdefghij"), 6))
    f = ev.factors(d, n_boot=200).iloc[0]
    assert np.isclose(f["k"], 2.0) and f["ci_lo"] <= 2.0 <= f["ci_hi"] and f["ci_hi"] - f["ci_lo"] < 1e-9


def test_sample_weights_and_split():
    """weight รวม = จำนวนภาพในประชากร · กล้องหนึ่งอยู่ชุดเดียว"""
    rows = []
    for cam in [f"c{i}" for i in range(10)]:
        for ph, n in [("day", 40), ("night", 8), ("twilight", 5)]:
            for i in range(n):
                rows.append({"camera_id": cam, "file": f"{cam}_{ph}_{i}.jpg", "date": f"2026-08-{25 + i % 7}",
                             "hour": 12, "phase": ph, "width": 352, "height": 288, "n_4wheel_raw": i % 4})
    pop = pd.DataFrame(rows)
    med = pop.groupby(["camera_id", "phase"])["n_4wheel_raw"].transform("median")
    pop["density"] = np.where(pop["n_4wheel_raw"] > med, "high", "low")
    s = sample.draw(pop, seed=1)
    assert len(s) == 10 * 3 * 2
    assert np.isclose(s["weight"].sum(), len(pop))
    assert s.groupby("camera_id")["split"].nunique().max() == 1
    assert (s["split"] == "tune").sum() == 6 * 6
