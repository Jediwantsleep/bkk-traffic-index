"""ระยะ 5: วิเคราะห์ดัชนี (ใช้ใน notebooks/05_index_analysis.ipynb)

ฟังก์ชันอ่านตารางจาก index/calibrated.py แล้วคืน DataFrame (ไม่เขียนไฟล์)

  level_profile      คัน/ภาพ รายชั่วโมง วันธรรมดา vs เสาร์อาทิตย์ (ก่อน/หลังคูณ k) + CI สุ่มกล้อง
  weekend_effect     เสาร์อาทิตย์ต่างจากวันธรรมดาเท่าไร: ทั้งเมือง (CI สุ่มกล้อง) + รายกล้อง (Wilcoxon + BH)
  camera_profiles    โปรไฟล์ 15 ชม. ต่อกล้อง (หารค่าเฉลี่ยของกล้อง → เหลือแต่ "รูปร่าง")
  cluster_profiles   k-means บนโปรไฟล์ + silhouette
  rings              ระยะห่างจากใจกลางเมือง (สยาม) → วงใน / กลาง / นอก
  zone_daily         ดัชนีรายวันแยกกลุ่มกล้อง (เฉพาะกล้องที่ใช้ได้ทั้งช่วงอ้างอิงและวันนั้น)
  subsample          จำลองเก็บภาพครึ่งเดียว → error จากการเห็นแค่ภาพนิ่งทุก 10 นาที
  k_draws            สุ่ม k ตาม CI → error จากตัวคูณปรับ
  sensitivity        เปลี่ยนสมมติฐาน (ช่วงอ้างอิง, ไม่ตัดรถจอด, ไม่คูณ k, ตารางสมดุล) แล้วดัชนีเปลี่ยนเท่าไร
"""
import numpy as np
import pandas as pd

from bkk_traffic.index import calibrated as cal

CENTER = (13.7466, 100.5347)   # สยาม (ใช้แบ่งวงระยะทาง)
WEEKEND = ("Sat", "Sun")


def daytype(dates) -> pd.Series:
    wd = pd.to_datetime(pd.Series(dates)).dt.day_name().str[:3]
    return np.where(wd.isin(WEEKEND), "weekend", "weekday")


def _boot_mean(mat: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """ค่าเฉลี่ยข้ามแถว (กล้อง) + 95% CI bootstrap สุ่มแถว · mat: กล้อง × อะไรก็ได้ (NaN ข้าม)"""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(mat), size=(n_boot, len(mat)))
    boot = np.nanmean(mat[pick], axis=1)
    return np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0)


def level_profile(h: pd.DataFrame, cfg: dict, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """คัน/ภาพ เฉลี่ยทั้งเมือง ต่อ ชั่วโมง × ประเภทวัน · ทั้งดิบและหลังคูณ k
    ค่าของกล้อง = เฉลี่ยข้ามวันก่อน แล้วค่อยเฉลี่ยข้ามกล้อง (กล้องละ 1 เสียงเท่ากัน)"""
    v = h[h["n_detected"] >= cfg["index"]["min_images_hour"]].assign(daytype=lambda d: daytype(d["date"]))
    cam = v.groupby(["daytype", "camera_id", "hour"])[["mean_4wheel", "mean_4wheel_cal"]].mean()
    rows = []
    for dt_, g in cam.groupby(level="daytype"):
        for col, name in (("mean_4wheel", "raw"), ("mean_4wheel_cal", "cal")):
            m = g[col].unstack("hour")
            lo, hi = _boot_mean(m.to_numpy(), n_boot, seed)
            rows.append(pd.DataFrame({"daytype": dt_, "series": name, "hour": m.columns,
                                      "mean": m.mean().to_numpy(), "ci_lo": lo, "ci_hi": hi}))
    return pd.concat(rows, ignore_index=True)


def weekend_effect(ixh: pd.DataFrame, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """เทียบเสาร์อาทิตย์กับวันธรรมดา **นอกช่วงอ้างอิง** (ไม่ให้วันอ้างอิงที่ ~100 โดยนิยามมาปน)

    รายกล้อง: ต่อชั่วโมง h หา d_h = เฉลี่ยดัชนีเสาร์อาทิตย์ − เฉลี่ยดัชนีวันธรรมดา (จับคู่ชั่วโมงเดียวกัน)
              ทดสอบ Wilcoxon signed-rank ว่ามัธยฐานของ d_h = 0 ไหม → ปรับ p ด้วย Benjamini–Hochberg (100 กล้อง)
    ทั้งเมือง: เฉลี่ย ratio (weekend/weekday) ข้ามกล้อง + CI bootstrap สุ่มกล้อง
    คืน (per_camera, city)
    """
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests

    v = ixh[ixh["valid"] & ~ixh["in_reference"]].assign(daytype=lambda d: daytype(d["date"]))
    m = v.groupby(["camera_id", "hour", "daytype"])["idx"].mean().unstack("daytype").dropna()
    rows = []
    for cam_id, g in m.groupby(level="camera_id"):
        d = g["weekend"] - g["weekday"]
        p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
        rows.append({"camera_id": cam_id, "n_hours": len(d), "weekday": g["weekday"].mean(),
                     "weekend": g["weekend"].mean(), "diff": d.mean(), "p": p})
    per = pd.DataFrame(rows)
    per["ratio"] = per["weekend"] / per["weekday"]
    ok = per["p"].notna()
    per.loc[ok, "p_bh"] = multipletests(per.loc[ok, "p"], alpha=alpha, method="fdr_bh")[1]
    per["sig_raw"] = per["p"] < alpha
    per["sig_bh"] = per["p_bh"] < alpha
    lo, hi = _boot_mean(per[["ratio", "diff"]].to_numpy(), n_boot, seed)
    city = pd.DataFrame({"stat": ["ratio", "diff"], "mean": per[["ratio", "diff"]].mean().to_numpy(),
                         "ci_lo": lo, "ci_hi": hi, "n_cameras": len(per)})
    return per, city


def camera_profiles(h: pd.DataFrame, cfg: dict, col: str = "mean_4wheel_cal", dates=None) -> pd.DataFrame:
    """กล้อง × ชั่วโมง: คัน/ภาพ เฉลี่ยข้ามวัน แล้วหารด้วยค่าเฉลี่ยของกล้อง → 1.0 = ระดับปกติของกล้องนั้น
    ใช้วันธรรมดาเป็นค่าเริ่มต้น (เสาร์อาทิตย์รูปร่างต่าง จะปนกัน) · กล้องที่ขาดชั่วโมงใดตัดทิ้ง"""
    v = h[h["n_detected"] >= cfg["index"]["min_images_hour"]]
    if dates is None:
        v = v[daytype(v["date"]) == "weekday"]
    else:
        v = v[v["date"].isin(dates)]
    m = v.groupby(["camera_id", "hour"])[col].mean().unstack("hour").dropna()
    m = m[m.mean(axis=1) > 0]
    return m.div(m.mean(axis=1), axis=0)


def cluster_profiles(prof: pd.DataFrame, ks=range(2, 7), seed: int = 0):
    """k-means บนโปรไฟล์ (รูปร่าง) ลองหลาย k → คืน (ตาราง silhouette, dict k → label Series)"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = prof.to_numpy()
    scores, labels = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
        # เรียงเลขกลุ่มตามขนาด (0 = กลุ่มใหญ่สุด) ให้ผลอ่านง่ายและคงที่
        order = pd.Series(km.labels_).value_counts().index
        relabel = {old: new for new, old in enumerate(order)}
        labels[k] = pd.Series([relabel[x] for x in km.labels_], index=prof.index, name="cluster")
        scores.append({"k": k, "silhouette": silhouette_score(X, km.labels_), "inertia": km.inertia_})
    return pd.DataFrame(scores), labels


def haversine_km(lat, lon, lat0=CENTER[0], lon0=CENTER[1]):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def rings(info: pd.DataFrame, edges=(0, 5, 10, np.inf), names=("inner <5km", "middle 5-10km", "outer >10km")):
    out = info[["camera_id", "latitude", "longitude"]].copy()
    out["camera_id"] = out["camera_id"].astype(str)
    out["dist_km"] = haversine_km(out["latitude"], out["longitude"])
    out["ring"] = pd.cut(out["dist_km"], list(edges), labels=list(names), right=False).astype(str)
    return out


def zone_daily(ixh: pd.DataFrame, cfg: dict, groups: pd.Series, n_boot: int = 1000, seed: int = 0):
    """ดัชนีรายวันแยกกลุ่ม (groups: camera_id → ชื่อกลุ่ม) · ใช้ city_daily เดิมกับกล้องในกลุ่ม
    min_city_cameras ลดตามสัดส่วนขนาดกลุ่ม (กลุ่มเล็กมีกล้องน้อยอยู่แล้ว)"""
    out = []
    n_all = ixh["camera_id"].nunique()
    for name, cams in groups.groupby(groups):
        sub = ixh[ixh["camera_id"].isin(cams.index)]
        c = {**cfg, "index": {**cfg["index"],
                              "min_city_cameras": max(3, round(cfg["index"]["min_city_cameras"] * len(cams) / n_all))}}
        out.append(cal.city_daily(sub, c, n_boot, seed).assign(group=name, group_size=len(cams)))
    return pd.concat(out, ignore_index=True)


def _city_idx(images, cfg, k, col="mean_4wheel_cal", ref_dates=None) -> pd.Series:
    h = cal.hourly(images, k, cfg, with_phase=False)
    ixh = cal.index_hourly(h, cfg, col, ref_dates)
    return cal.city_daily(ixh, cfg, n_boot=0).set_index("date")["idx"]


def subsample(images: pd.DataFrame, cfg: dict, k, reps: int = 100, frac: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """จำลองว่าถ้ากล้องถ่ายแค่ครึ่งหนึ่งของภาพ (สุ่ม) ดัชนีรายวันจะเปลี่ยนเท่าไร

    ความแปรปรวนของค่าเฉลี่ย ∝ 1/จำนวนภาพ → Var(ครึ่ง) ≈ 2·Var(เต็ม)
    การสุ่มครึ่งหนึ่งจากข้อมูลเต็มที่ตายตัว: Var(ครึ่ง | เต็ม) ≈ Var(ครึ่ง) − Var(เต็ม) ≈ Var(เต็ม)
    ดังนั้น SD ของผลจำลอง ≈ SD ของดัชนีจริงที่เกิดจากการเห็นแค่ภาพนิ่งทุก 10 นาที (sd_stills)

    ล็อกชุด กล้อง×วัน×ชั่วโมง ที่ใช้ ให้เท่ากับข้อมูลเต็ม (วัดเฉพาะ noise จากการสุ่มภาพ
    ไม่ให้กล้องหลุดเกณฑ์จนองค์ประกอบเปลี่ยน เช่น 27 ส.ค. กล้องส่วนใหญ่มีพอดี 12 ชั่วโมง)
    """
    det = images[images["n_4wheel"].notna()]
    full = cal.index_hourly(cal.hourly(det, k, cfg, with_phase=False), cfg)
    days = cal._daily_cam(full, cfg["index"]["min_hours_day"])[["camera_id", "date"]]
    keep = full.loc[full["valid"], ["camera_id", "date", "hour"]].merge(days, on=["camera_id", "date"])
    c = {**cfg, "index": {**cfg["index"], "min_images_hour": 1, "min_hours_day": 0}}

    def city(ixh):
        ixh = ixh.merge(keep, on=["camera_id", "date", "hour"])
        return cal.city_daily(ixh, c, n_boot=0).set_index("date")["idx"]

    base = city(full)
    rng = np.random.default_rng(seed)
    sims = []
    for r in range(reps):
        sub = det[rng.random(len(det)) < frac]
        sims.append(city(cal.index_hourly(cal.hourly(sub, k, c, with_phase=False), c)).rename(r))
    sim = pd.concat(sims, axis=1)
    return pd.DataFrame({"idx": base, "sim_mean": sim.mean(axis=1), "sd_stills": sim.std(axis=1)})


def k_draws(images: pd.DataFrame, cfg: dict, kt: pd.DataFrame, reps: int = 100, seed: int = 0) -> pd.DataFrame:
    """สุ่ม k ของแต่ละแสงจาก log-normal ที่ 95% CI ตรงกับ calibration.toml แล้วดูว่า
    (ก) ดัชนีรายวัน และ (ข) ระดับ คัน/ภาพ ทั้งเมือง เปลี่ยนเท่าไร"""
    rng = np.random.default_rng(seed)
    sd = (np.log(kt["ci_hi"]) - np.log(kt["ci_lo"])) / (2 * 1.96)
    det = images[images["n_4wheel"].notna()]
    idx, lvl = [], []
    for r in range(reps):
        k = np.exp(np.log(kt["k"]) + rng.normal(size=len(kt)) * sd)
        idx.append(_city_idx(det, cfg, k).rename(r))
        lvl.append((det["n_4wheel"] * det["phase"].map(k)).mean())
    idx = pd.concat(idx, axis=1)
    return pd.DataFrame({"idx_sd": idx.std(axis=1)}), pd.Series(lvl, name="level")


def sensitivity(images: pd.DataFrame, cfg: dict, k, alt_refs: dict | None = None) -> pd.DataFrame:
    """ดัชนีรายวันภายใต้สมมติฐานต่าง ๆ (คอลัมน์ = สถานการณ์)"""
    det = images[images["n_4wheel"].notna()]
    out = {"main": _city_idx(det, cfg, k),
           "no k (raw counts)": _city_idx(det, cfg, k, col="mean_4wheel"),
           "no parked/ROI filter, no k": _city_idx(det, cfg, k, col="mean_4wheel_raw")}
    for name, ref in (alt_refs or {}).items():
        c = {**cfg, "index": {**cfg["index"], "reference_dates": ref}}
        out[name] = _city_idx(det, c, k, ref_dates=ref)
    # ตารางสมดุล: เฉพาะกล้องที่ใช้ได้ครบทุกวัน (ตัดผลของกล้องหาย)
    h = cal.hourly(det, k, cfg, with_phase=False)
    ixh = cal.index_hourly(h, cfg)
    d = cal._daily_cam(ixh, cfg["index"]["min_hours_day"])
    full = d.groupby("camera_id")["date"].nunique()
    full = full[full == d["date"].nunique()].index
    out[f"balanced panel ({len(full)} cams)"] = cal.city_daily(ixh[ixh["camera_id"].isin(full)], cfg, 0) \
        .set_index("date")["idx"]
    return pd.DataFrame(out)
