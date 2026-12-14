"""ระยะ 4: error budget — เทียบป้ายมือ (จุดต่อคัน) กับกรอบ YOLO

ปริมาณที่ต้องการวัด ("ค่าจริง") ต่อภาพ = จำนวนรถที่ **ไม่จอด** และจุดล้อแตะพื้นอยู่ใน **ROI**
  ตรงกับสิ่งที่ gold นับ (n_4wheel = car+bus+truck ที่ conf >= threshold, ใน ROI, ไม่ถูกตัดว่าจอด)

ขั้นตอน
  1. จับคู่กรอบกับจุด (match): เรียงกรอบตาม conf มาก→น้อย กรอบหนึ่งจับจุดที่ยังว่างซึ่งอยู่ในกรอบ
     (ยอมให้จุดเลยขอบล่างลงมาเล็กน้อย) ได้ 1 จุด → TP · กรอบที่ไม่มีจุด = FP · จุดที่ไม่มีกรอบ = FN
     ใช้กับ recall / precision รายคัน (ไม่สนใจ ROI/จอด เพื่อวัดตัว detector ล้วน ๆ)
  2. ความคลาดเคลื่อนของจำนวน (count): P = จำนวนที่ระบบนับ, T = ค่าจริง → MAE, bias ratio = ΣP/ΣT
     ทุกค่าถ่วงด้วย weight ของภาพ (จาก sample.py) → เป็นค่าของ "ภาพทั้งหมด" ไม่ใช่ของตัวอย่างที่ oversample กลางคืน
  3. จูน threshold บน **ชุดจูนเท่านั้น**: ไล่ 0.05–0.80 เลือกค่าที่ MAE ต่ำสุด
  4. ตัวคูณปรับต่อช่วงแสง k = ΣwT / ΣwP (ratio estimator) + bootstrap CI แบบสุ่มกล้อง (cluster)
     สุ่มกล้องไม่ใช่สุ่มภาพ เพราะภาพในกล้องเดียวกันพลาดคล้ายกัน (มุม ระยะ ต้นไม้บัง)
  5. ชุดทดสอบ: ใช้ threshold + k จากชุดจูน มาวัดครั้งเดียว (--final) ทุกครั้งที่เปิดถูกจดใน labels/test_opened.json

    python -m bkk_traffic.calibrate.evaluate              # ชุดจูน → reports/error_budget.md
    python -m bkk_traffic.calibrate.evaluate --final      # + ชุดทดสอบ (ทำครั้งเดียวตอนจบ)
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic import config
from bkk_traffic.calibrate import labels as labels_mod
from bkk_traffic.detect import roi as roi_mod
from bkk_traffic.paths import CONFIG, LABELS, ROOT, SILVER

# กลุ่มที่เทียบ: ป้ายมือ ↔ คลาสของ YOLO
GROUPS = {"4wheel": (("car", "big"), ("car", "bus", "truck")),
          "moto": (("moto",), ("motorcycle",))}
THRESHOLDS = np.round(np.arange(0.05, 0.801, 0.05), 2)
TEST_LOG = LABELS / "test_opened.json"
REPORT = ROOT / "reports" / "error_budget.md"
CALIB = CONFIG / "calibration.toml"


# ---------- เตรียมข้อมูล ----------
def _in_roi(cam: str, x: np.ndarray, y: np.ndarray, cache: dict) -> np.ndarray:
    if cam not in cache:
        r = roi_mod.load(cam)
        cache[cam] = roi_mod.mask(r) if r else None
    m = cache[cam]
    if m is None:  # กล้องไม่มี ROI = นับทั้งภาพ (เหมือน gold)
        return np.ones(len(x), bool)
    xi = np.clip(np.floor(x).astype(int), 0, m.shape[1] - 1)
    yi = np.clip(np.floor(y).astype(int), 0, m.shape[0] - 1)
    return m[yi, xi].astype(bool)


def pred_boxes(files: pd.DataFrame, cfg: dict | None = None, silver: Path = SILVER) -> pd.DataFrame:
    """กรอบ YOLO ทั้งหมด (conf >= 0.05) ของภาพในตัวอย่าง + ธง parked, in_roi"""
    cfg = cfg or config.load()
    det = silver / "detections" / cfg["detector"]["tag"]
    out, cache = [], {}
    for cam, g in files.groupby("camera_id"):
        b = pd.read_parquet(det / f"boxes_camera_{cam}.parquet")
        b["box_idx"] = np.arange(len(b))   # ตรงกับ parked.py / gold
        b = b[b["file"].isin(set(g["file"]))]
        pk = det / f"parked_camera_{cam}.parquet"
        if pk.exists():
            b = b.merge(pd.read_parquet(pk, columns=["box_idx", "parked"]), on="box_idx", how="left")
        b["parked"] = b.get("parked", pd.Series(False, index=b.index)).fillna(False).astype(bool)
        b["camera_id"] = str(cam)
        b["in_roi"] = _in_roi(str(cam), ((b["x1"] + b["x2"]) / 2).to_numpy(), (b["y2"] - 0.5).clip(lower=0).to_numpy(), cache)
        out.append(b)
    cols = ["camera_id", "file", "box_idx", "cls", "conf", "x1", "y1", "x2", "y2", "parked", "in_roi"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def truth_points(path: Path = labels_mod.LABEL_FILE) -> pd.DataFrame:
    p = labels_mod.points(path)
    cache = {}
    p["in_roi"] = False
    for cam, idx in p.groupby("camera_id").groups.items():
        p.loc[idx, "in_roi"] = _in_roi(cam, p.loc[idx, "x"].to_numpy(), p.loc[idx, "y"].to_numpy(), cache)
    return p


# ---------- จับคู่ ----------
def match_image(boxes: pd.DataFrame, pts: pd.DataFrame, slack: float = 0.15) -> np.ndarray:
    """คืน index ของจุดที่จับคู่กับแต่ละกรอบ (-1 = ไม่มี) · กรอบเรียง conf มาก→น้อย จับจุดว่างที่อยู่ในกรอบ ใกล้จุดกลางขอบล่างที่สุด

    จุดอยู่ "ในกรอบ" ถ้า x1-2 <= x <= x2+2 และ y1 <= y <= y2 + max(3, slack × ความสูงกรอบ)
    (คนแตะที่ล้อ ซึ่งมักต่ำกว่าขอบล่างของกรอบนิดหน่อย)
    """
    pair = np.full(len(boxes), -1)
    pm = np.zeros(len(pts), bool)
    if not len(boxes) or not len(pts):
        return pair
    px, py = pts["x"].to_numpy(float), pts["y"].to_numpy(float)
    B = boxes[["x1", "y1", "x2", "y2"]].to_numpy(float)
    for i in np.argsort(-boxes["conf"].to_numpy(), kind="stable"):
        x1, y1, x2, y2 = B[i]
        ok = (~pm) & (px >= x1 - 2) & (px <= x2 + 2) & (py >= y1) & (py <= y2 + max(3.0, slack * (y2 - y1)))
        if ok.any():
            d = np.hypot(px - (x1 + x2) / 2, py - y2)
            j = np.flatnonzero(ok)[np.argmin(d[ok])]
            pm[j] = True
            pair[i] = j
    return pair


def per_image(tab: pd.DataFrame, boxes: pd.DataFrame, pts: pd.DataFrame, thr: float,
              group: str = "4wheel", filters: bool = True) -> pd.DataFrame:
    """1 แถว/ภาพที่ติดป้ายแล้ว: T (ค่าจริง), P (ที่ระบบนับ), tp/fp/fn รายคัน ณ threshold thr"""
    tcls, pcls = GROUPS[group]
    t = tab[tab["labeled"] & ~tab["bad"].fillna(False).astype(bool)]
    bx = boxes[boxes["cls"].isin(pcls) & (boxes["conf"] >= thr)]
    pt = pts[pts["cls"].isin(tcls)]
    bx_g, pt_g = dict(tuple(bx.groupby("file"))), dict(tuple(pt.groupby("file")))
    empty_b, empty_p = bx.iloc[:0], pt.iloc[:0]
    rows = []
    for f in t["file"]:
        b, p = bx_g.get(f, empty_b), pt_g.get(f, empty_p)
        pair = match_image(b, p)
        tp = int((pair >= 0).sum())
        if filters:
            T = int((p["in_roi"] & ~p["parked"]).sum())
            P = int((b["in_roi"] & ~b["parked"]).sum())
        else:
            T, P = len(p), len(b)
        rows.append({"file": f, "T": T, "P": P, "tp": tp, "fp": len(b) - tp, "fn": len(p) - tp,
                     "n_pts": len(p)})
    keep = ["file", "camera_id", "split", "phase", "density", "weight", "road", "hour"]
    return t[keep].merge(pd.DataFrame(rows, columns=["file", "T", "P", "tp", "fp", "fn", "n_pts"]), on="file")


# ---------- สรุป ----------
def summarize(df: pd.DataFrame, by: list[str] | None = None, k: float | pd.Series = 1.0) -> pd.DataFrame:
    """ค่าถ่วงน้ำหนัก: MAE, bias ratio = ΣwP/ΣwT, recall, precision · k = ตัวคูณปรับ (คูณ P ก่อนเทียบ)"""
    d = df.assign(Pk=df["P"] * k)

    def agg(g):
        w = g["weight"]
        sT, sP = (w * g["T"]).sum(), (w * g["Pk"]).sum()
        tp, fp, fn = (w * g["tp"]).sum(), (w * g["fp"]).sum(), (w * g["fn"]).sum()
        return pd.Series({
            "n_images": len(g), "n_cameras": g["camera_id"].nunique(),
            "mean_T": sT / w.sum(), "mean_P": sP / w.sum(),
            "bias_ratio": sP / sT if sT else np.nan,
            "MAE": (w * (g["Pk"] - g["T"]).abs()).sum() / w.sum(),
            "recall": tp / (tp + fn) if tp + fn else np.nan,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
        })
    ints = {"n_images": int, "n_cameras": int}
    if not by:
        return agg(d).to_frame().T.astype(ints)
    return d.groupby(by, observed=True).apply(agg, include_groups=False).reset_index().astype(ints)


def sweep(tab, boxes, pts, group: str = "4wheel", thresholds=THRESHOLDS) -> pd.DataFrame:
    rows = []
    for thr in thresholds:
        s = summarize(per_image(tab, boxes, pts, float(thr), group)).iloc[0]
        rows.append({"threshold": float(thr), **s.to_dict()})
    return pd.DataFrame(rows)


def best_threshold(sw: pd.DataFrame) -> float:
    return float(sw.loc[sw["MAE"].idxmin(), "threshold"])


def factors(df: pd.DataFrame, by: str = "phase", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """ตัวคูณปรับ k = ΣwT/ΣwP ต่อกลุ่ม + 95% CI จาก bootstrap แบบสุ่มกล้อง"""
    rng = np.random.default_rng(seed)
    out = []
    for key, g in df.groupby(by):
        cams = g["camera_id"].unique()
        per_cam = g.assign(wT=g["weight"] * g["T"], wP=g["weight"] * g["P"]).groupby("camera_id")[["wT", "wP"]].sum()
        k = per_cam["wT"].sum() / per_cam["wP"].sum() if per_cam["wP"].sum() else np.nan
        boot = []
        for _ in range(n_boot):
            s = per_cam.iloc[rng.integers(0, len(cams), len(cams))].sum()
            if s["wP"] > 0:
                boot.append(s["wT"] / s["wP"])
        lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
        out.append({by: key, "k": k, "ci_lo": lo, "ci_hi": hi, "n_images": len(g), "n_cameras": len(cams)})
    return pd.DataFrame(out)


def parked_check(boxes, pts, thr: float) -> pd.DataFrame:
    """ธงจอดของ detect/parked.py เทียบกับป้ายมือ (เฉพาะคู่ที่จับได้)"""
    rows = []
    bx = boxes[boxes["cls"].isin(GROUPS["4wheel"][1]) & (boxes["conf"] >= thr)]
    pt = pts[pts["cls"].isin(GROUPS["4wheel"][0])]
    pt_g = dict(tuple(pt.groupby("file")))
    for f, b in bx.groupby("file"):
        p = pt_g.get(f)
        if p is None:
            continue
        for i, j in enumerate(match_image(b, p)):
            if j >= 0:
                rows.append({"label_parked": bool(p["parked"].iloc[j]), "yolo_parked": bool(b["parked"].iloc[i])})
    d = pd.DataFrame(rows, columns=["label_parked", "yolo_parked"])
    return pd.crosstab(d["label_parked"], d["yolo_parked"]) if len(d) else d


# ---------- ชุดทดสอบ ----------
def open_test(note: str = "") -> int:
    log = json.loads(TEST_LOG.read_text(encoding="utf-8")) if TEST_LOG.exists() else []
    log.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "note": note})
    TEST_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return len(log)


# ---------- รวม ----------
def run(final: bool = False, write: bool = True) -> dict:
    tab = labels_mod.table()
    lab = tab[tab["labeled"]]
    if lab.empty:
        raise SystemExit("ยังไม่มีป้าย: ติดป้ายใน data/label_tool.html แล้ว import ก่อน")
    boxes = pred_boxes(lab[["camera_id", "file"]])
    pts = truth_points()
    tune_tab = tab[tab["split"] == "tune"]
    res = {"n_labeled": int(lab.shape[0]), "n_tune": int(tune_tab["labeled"].sum())}
    res["sweep"] = {g: sweep(tune_tab, boxes, pts, g) for g in GROUPS}
    thr = best_threshold(res["sweep"]["4wheel"])
    res["threshold"] = thr
    df = per_image(tune_tab, boxes, pts, thr)
    res["tune_by_phase"] = summarize(df, ["phase"])
    res["tune_by_road"] = summarize(df, ["road"])
    res["tune_by_density"] = summarize(df, ["density"])
    res["factors"] = factors(df)
    res["parked"] = parked_check(boxes[boxes["file"].isin(tune_tab["file"])], pts, thr)
    res["moto"] = summarize(per_image(tune_tab, boxes, pts, thr, "moto"), ["phase"])
    if final:
        res["test_opened"] = open_test(f"threshold={thr}")
        tdf = per_image(tab[tab["split"] == "test"], boxes, pts, thr)
        k = tdf["phase"].map(res["factors"].set_index("phase")["k"]).fillna(1.0)
        res["test_raw"] = summarize(tdf, ["phase"])
        res["test_corrected"] = summarize(tdf, ["phase"], k=k)
    if write:
        write_report(res)
    return res


def _md(df: pd.DataFrame, digits: int = 2) -> str:
    d = df.copy()
    for c in d.select_dtypes("number"):
        d[c] = d[c].round(digits)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    return "\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)])


def write_report(res: dict, path: Path = REPORT) -> Path:
    sw = res["sweep"]["4wheel"]
    L = [
        "# Error budget (ระยะ 4) — สร้างอัตโนมัติโดย `calibrate/evaluate.py`",
        "",
        f"ป้ายมือ {res['n_labeled']} ภาพ (ชุดจูน {res['n_tune']}) · ค่าจริง = รถไม่จอดใน ROI · ทุกค่าถ่วงด้วย weight ของภาพ",
        "",
        f"## threshold (ชุดจูน) → เลือก **{res['threshold']}** (MAE ต่ำสุด, รถ 4 ล้อ)",
        "", _md(sw[["threshold", "mean_T", "mean_P", "bias_ratio", "MAE", "recall", "precision"]]), "",
        "## แยกตามแสง", "", _md(res["tune_by_phase"]), "",
        "## แยกตามสภาพถนน", "", _md(res["tune_by_road"]), "",
        "## แยกตามความหนาแน่น", "", _md(res["tune_by_density"]), "",
        "## ตัวคูณปรับ k = ΣT/ΣP (95% CI bootstrap สุ่มกล้อง)", "", _md(res["factors"]), "",
        "## มอเตอร์ไซค์ (threshold เดียวกัน)", "", _md(res["moto"]), "",
        "## ธงรถจอด (parked.py) เทียบป้ายมือ: แถว = ป้ายมือ, คอลัมน์ = parked.py", "",
        _md(res["parked"].reset_index()) if len(res["parked"]) else "(ยังไม่มีคู่)", "",
    ]
    if "test_raw" in res:
        L += [f"## ชุดทดสอบ (เปิดครั้งที่ {res['test_opened']})", "", "ก่อนปรับ:", "", _md(res["test_raw"]), "",
              "หลังคูณ k จากชุดจูน:", "", _md(res["test_corrected"]), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    f = res["factors"]
    toml = [f"# สร้างโดย calibrate/evaluate.py จากชุดจูน {res['n_tune']} ภาพ · ใช้ในระยะ 5",
            f"threshold_4wheel = {res['threshold']}", "", "[factor_4wheel]"]
    toml += [f'{r.phase} = {{ k = {r.k:.4f}, ci_lo = {r.ci_lo:.4f}, ci_hi = {r.ci_hi:.4f}, n_images = {r.n_images} }}'
             for r in f.itertuples()]
    CALIB.write_text("\n".join(toml) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="เปิดชุดทดสอบ (ทำครั้งเดียวตอนจูนเสร็จ)")
    a = ap.parse_args()
    r = run(final=a.final)
    print(f"threshold = {r['threshold']}\n{r['tune_by_phase']}\n{r['factors']}\n→ {REPORT}, {CALIB}")
