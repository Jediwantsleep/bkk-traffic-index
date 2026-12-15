"""ระยะ 4 (ตรวจซ้ำ): แตะรถไกลที่ตกหล่นในป้าย v1

ผู้ใช้เล่าว่าตอนติดป้าย v1 มักข้ามรถที่อยู่ไกล → ค่าจริง T อาจต่ำไป (k ต่ำไป, precision ดูแย่เกินจริง)
วิธีวัด: เลือกภาพชุดจูนที่ติดแล้ว ~50 ภาพ (แบ่งตามแสง, กระจายกล้อง) เปิดหน้าตรวจซ้ำที่โชว์จุดเดิม (ล็อกไว้)
ให้แตะเพิ่มเฉพาะคันที่ตกหล่น → labels_v2.json = v1 ทุกภาพ + จุดที่เพิ่ม (ช่องที่ 5 = 1)
ไม่แตะ labels_v1.json · 15 ธ.ค. ขยายเป็นทุกภาพ (รวมชุดทดสอบ) ด้วย extend

    python -m bkk_traffic.calibrate.recheck pick      # → labels/recheck_v2.csv (ภาพที่จะตรวจซ้ำ)
    python -m bkk_traffic.calibrate.recheck extend    # ขยายเป็นทุกภาพที่ติดป้ายแล้ว (tune ก่อน แล้ว test)
    python -m bkk_traffic.calibrate.recheck tool      # → data/recheck_tool.html (ฝังภาพ ห้าม commit)
    python -m bkk_traffic.calibrate.recheck import <labels_recheck.json>   # → labels/labels_v2.json
    python -m bkk_traffic.calibrate.recheck report    # ขาดไปเท่าไร ตรงไหนในภาพ (ใช้แค่ json/csv)
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.calibrate import labels as labels_mod
from bkk_traffic.calibrate import sample as sample_mod
from bkk_traffic.detect import roi as roi_mod
from bkk_traffic.paths import DATA, LABELS, RAW

PICK = LABELS / "recheck_v2.csv"
V2 = LABELS / "labels_v2.json"
SEED = 20261215
DUP_PX, DUP_FRAC, DUP_MAX = 4.0, 18.0, 18.0  # รัศมีแตะทับ: 4 px ที่ขอบบน → 18 px ที่ขอบล่าง (ภาพ 352×288)


def pick(n: int = 50, seed: int = SEED, out: Path = PICK) -> pd.DataFrame:
    """ชุดจูนที่ติดแล้ว (ไม่ bad) แบ่งเท่า ๆ กันตามแสง · ในแต่ละแสงกล้องละไม่เกิน 1 ภาพก่อน แล้วค่อยเติม"""
    s = sample_mod.load()
    v1 = labels_mod.load(labels_mod.LABEL_FILE_V1)
    s = s[(s["split"] == "tune") & s["file"].map(lambda f: f in v1 and v1[f].get("done") and not v1[f].get("bad"))]
    rng = np.random.default_rng(seed)
    phases = sorted(s["phase"].unique())
    quota = {p: n // len(phases) + (i < n % len(phases)) for i, p in enumerate(phases)}
    rows = []
    for p in phases:
        g = s[s["phase"] == p].sample(frac=1, random_state=int(rng.integers(1 << 31)))
        g = g.assign(_dup=g.groupby("camera_id").cumcount()).sort_values("_dup", kind="stable")
        rows.append(g.head(quota[p]).drop(columns="_dup"))
    out_df = pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    out_df.insert(0, "r", range(1, len(out_df) + 1))
    out_df.to_csv(out, index=False, encoding="utf-8")
    return out_df


def extend(out: Path = PICK) -> pd.DataFrame:
    """ขยายเป็นทุกภาพที่ติดป้ายแล้ว (ชุดจูนที่เหลือก่อน แล้วชุดทดสอบ) ต่อท้ายรายการเดิม · ผู้ใช้เลือก 15 ธ.ค.
    หลังเห็นว่า 50 ภาพแรกขาด +56% → ตรวจซ้ำทั้งหมดเพื่อให้ k และผลชุดทดสอบมาจากป้ายชุดเดียวกัน"""
    cur = pd.read_csv(out)
    s = sample_mod.load()
    v1 = labels_mod.load(labels_mod.LABEL_FILE_V1)
    s = s[s["file"].map(lambda f: f in v1 and v1[f].get("done") and not v1[f].get("bad")) & ~s["file"].isin(cur["file"])]
    s = s.assign(_t=(s["split"] != "tune").astype(int)).sort_values(["_t", "order"]).drop(columns="_t")
    s.insert(0, "r", range(len(cur) + 1, len(cur) + len(s) + 1))
    out_df = pd.concat([cur, s], ignore_index=True)
    out_df.to_csv(out, index=False, encoding="utf-8")
    return out_df


def tool(out: Path = DATA / "recheck_tool.html", raw: Path = RAW) -> Path:
    p = pd.read_csv(PICK, dtype={"camera_id": str})
    v1 = labels_mod.load(labels_mod.LABEL_FILE_V1)
    items = []
    for r in p.itertuples():
        roi = roi_mod.load(r.camera_id) or {}
        b64 = base64.b64encode((raw / "cctv_images" / r.camera_id / r.file).read_bytes()).decode()
        items.append({"o": int(r.r), "cam": r.camera_id, "file": r.file, "phase": r.phase,
                      "img": "data:image/jpeg;base64," + b64, "roi": roi.get("polygons", []),
                      "old": [q[:4] for q in v1[r.file]["points"]]})
    tpl = Path(__file__).with_name("recheck_tool.html").read_text(encoding="utf-8")
    out.write_text(tpl.replace("/*__DATA__*/[]", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    return out


def import_file(src: Path, out: Path = V2) -> tuple[int, int]:
    """v2 = v1 ทุกภาพ + จุดที่แตะเพิ่ม (ต่อท้าย, ช่องที่ 5 = 1) เฉพาะภาพที่กด "เสร็จ" ในหน้าตรวจซ้ำ"""
    inp = json.loads(Path(src).read_text(encoding="utf-8"))
    inp = inp.get("labels", inp)
    pick_files = set(pd.read_csv(PICK)["file"])
    v2 = {f: dict(v, points=[list(q[:4]) + [0] for q in v["points"]]) for f, v in labels_mod.load(labels_mod.LABEL_FILE_V1).items()}
    n = n_pts = n_dup = 0
    for f, v in inp.items():
        if f not in pick_files or not v.get("done"):
            continue
        bad_cls = {q[2] for q in v["added"]} - set(labels_mod.CLS)
        if bad_cls:
            raise ValueError(f"{f}: ประเภทไม่รู้จัก {bad_cls}")
        added, dup = dedupe(v2[f]["points"], v["added"])
        v2[f]["points"] += [list(q[:4]) + [1] for q in added]
        v2[f].update(recheck=True, recheck_sec=v.get("sec"), recheck_at=v.get("at"), recheck_dup=dup)
        n += 1
        n_pts += len(added)
        n_dup += dup
    labels_mod.save(v2, out)
    return n, n_pts, n_dup


def dup_radius(y: float, img_h: float = 288.0) -> float:
    """รัศมีที่ถือว่าแตะทับคันเดิม (px ภาพจริง) โตตามระยะใกล้ เพราะรถใกล้ (ขอบล่าง) คันใหญ่
    ดูภาพแล้ว (15 ธ.ค.): ผู้ใช้แตะทับเกือบทุกคัน คันใกล้แตะห่างจุดเดิม 10–20 px, คันไกลห่างกันแค่ 3–6 px"""
    return float(np.clip(DUP_FRAC * y / img_h, DUP_PX, DUP_MAX))


def dedupe(old: list, new: list) -> tuple[list, int]:
    """ตัดจุดใหม่ที่แตะทับจุดเดิม · จับคู่ 1:1 จากคู่ที่ใกล้สุดก่อน (เทียบเป็นสัดส่วนของรัศมี)
    ผู้ใช้แตะทับจุดขาวไปด้วย (15 ธ.ค.) → ไม่ให้นับเป็นรถเพิ่ม · มอไซค์จับคู่กับมอไซค์, 4 ล้อกับ 4 ล้อ"""
    grp = lambda c: c == "moto"
    pairs = sorted((np.hypot(o[0] - q[0], o[1] - q[1]) / dup_radius(max(o[1], q[1])), i, j)
                   for i, o in enumerate(old) for j, q in enumerate(new) if grp(o[2]) == grp(q[2]))
    used_o, drop = set(), set()
    for d, i, j in pairs:
        if d >= 1:
            break
        if i not in used_o and j not in drop:
            used_o.add(i)
            drop.add(j)
    return [q for j, q in enumerate(new) if j not in drop], len(drop)


def points_v2(path: Path = V2) -> pd.DataFrame:
    """จุดของภาพที่ตรวจซ้ำแล้ว + added, in_roi, y_rel (0 = ขอบบน = ไกล)"""
    s = sample_mod.load().set_index("file")
    rows = []
    for f, v in labels_mod.load(path).items():
        if not v.get("recheck"):
            continue
        h = s.loc[f, "height"]
        for q in v["points"]:
            rows.append({"camera_id": v["camera_id"], "file": f, "phase": s.loc[f, "phase"], "x": q[0], "y": q[1],
                         "cls": q[2], "parked": bool(q[3]), "added": bool(q[4]), "y_rel": q[1] / h})
    p = pd.DataFrame(rows)
    from bkk_traffic.calibrate import evaluate  # import ช้า: config ต้องใช้ tomllib (py ≥3.11)
    cache = {}
    p["in_roi"] = False
    for cam, idx in p.groupby("camera_id").groups.items():
        p.loc[idx, "in_roi"] = evaluate._in_roi(cam, p.loc[idx, "x"].to_numpy(), p.loc[idx, "y"].to_numpy(), cache)
    return p


def report(path: Path = V2) -> dict:
    p = points_v2(path)
    four = p[p["cls"].isin(["car", "big"])]
    t = four[four["in_roi"] & ~four["parked"]]  # = นิยาม T ใน evaluate
    per = t.groupby(["file", "phase"]).agg(T_v1=("added", lambda a: int((~a).sum())), added=("added", "sum")).reset_index()
    per["T_v2"] = per["T_v1"] + per["added"]
    done = [f for f, v in labels_mod.load(path).items() if v.get("recheck")]  # รวมภาพที่ไม่มีรถเลย
    files = sample_mod.load().set_index("file").loc[done, ["phase"]].reset_index()
    per = files.merge(per, how="left").fillna({"T_v1": 0, "added": 0, "T_v2": 0})

    def ratio(g):
        return pd.Series({"ภาพ": len(g), "T_v1": int(g["T_v1"].sum()), "T_v2": int(g["T_v2"].sum()),
                          "v2/v1": g["T_v2"].sum() / max(g["T_v1"].sum(), 1),
                          "ภาพที่มีเพิ่ม": int((g["added"] > 0).sum())})
    by_phase = per.groupby("phase").apply(ratio, include_groups=False)
    by_phase.loc["รวม"] = ratio(per)
    bins = [0, .2, .4, .6, .8, 1.01]
    lab = ["0–20% (บนสุด/ไกล)", "20–40%", "40–60%", "60–80%", "80–100% (ใกล้)"]
    t = t.assign(zone=pd.cut(t["y_rel"], bins, labels=lab, right=False))
    by_zone = t.groupby("zone", observed=False)["added"].agg(v1=lambda a: int((~a).sum()), added="sum")
    by_zone["added/v1"] = by_zone["added"] / by_zone["v1"].replace(0, np.nan)
    return {"by_phase": by_phase, "by_zone": by_zone, "per_image": per, "points": p,
            "added_all": int(p["added"].sum()), "added_outside_T": int(p["added"].sum() - t["added"].sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "extend", "tool", "import", "report"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.cmd == "pick":
        d = pick()
        print(d.groupby("phase").size().to_string(), f"\n{len(d)} ภาพ {d['camera_id'].nunique()} กล้อง → {PICK}")
    elif a.cmd == "extend":
        d = extend()
        print(d.groupby(["split", "phase"]).size().to_string(), f"\nรวม {len(d)} ภาพ → {PICK}")
    elif a.cmd == "tool":
        print(tool())
    elif a.cmd == "import":
        n, k, d = import_file(Path(a.path))
        print(f"ตรวจซ้ำ {n} ภาพ แตะเพิ่ม {k} จุด (ตัดจุดที่แตะทับของเดิม {d}) → {V2}")
    else:
        r = report()
        pd.set_option("display.width", 200)
        print(r["by_phase"].round(3).to_string(), "\n")
        print(r["by_zone"].round(3).to_string())
        print(f"\nจุดที่เพิ่มทั้งหมด {r['added_all']} (นอก ROI/จอด/มอไซค์ {r['added_outside_T']})")
