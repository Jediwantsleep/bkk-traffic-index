"""ระยะ 6: ข้อมูลภายนอก × ดัชนี (ฝน, POI, เรื่องร้องเรียน)

6.1 ฝน (scrape/weather.py → data/external/weather_hourly.csv)
  rain_panel()      ดัชนีรายกล้อง-ชั่วโมง (นอกวันอ้างอิง) + ฝนของช่องกริดกล้องในชั่วโมงเดียวกัน
  rain_effect()     log(I/100) ~ ฝน(dry/light/heavy) + FE กล้อง + FE ชั่วโมง×ประเภทวัน [+ FE วัน]
                    SE cluster 2 ทาง (กล้อง, ช่วงเวลา) เพราะฝนเป็นสัญญาณระดับเมือง: ทุกกล้องเปียกพร้อมกัน
                    → n ที่มีผลจริง ≈ จำนวนช่วงเวลา (~70) ไม่ใช่ ~7,000 แถว
  rain_undercount() bias ของ YOLO (ΣP/ΣT) แยกตามฝน บนภาพป้ายมือชุดจูน (ไม่แตะชุดทดสอบ)

6.2 POI (scrape/poi.py → data/external/camera_poi.csv)
  camera_table()    1 แถว/กล้อง: ระดับ (คัน/ภาพ), เสาร์อาทิตย์/วันธรรมดา, ความชันพีคเช้า/เย็น, กลุ่มโปรไฟล์ (5.7)
                    + POI ใน 500 ม. + ระยะถึงสถานีรถไฟฟ้า + เรื่องร้องเรียน Traffy ใน 500 ม. + ระยะจากสยาม
  poi_correlations() Spearman ระหว่างตัวแปรกล้อง × ลักษณะพื้นที่ + BH (หลายคู่)
  poi_partial()     ตรวจซ้ำแบบควบคุมระยะจากใจกลาง + ความหนาแน่น POI (rank regression, HC1)
                    ⚠️ กล้องอยู่ใกล้กัน (spatial autocorrelation) → p ยังมองโลกในแง่ดีเกินไป

6.3 Traffy (scrape/traffy.py)
  flood_vs_rain()   สัดส่วนเรื่อง "น้ำท่วม/น้ำขัง" ~ ฝน 3 ชม. ก่อนหน้า (Poisson + offset log จำนวนเรื่อง, FE ชั่วโมง)
                    = ตรวจว่าข้อมูลฝนจากโมเดลตรงเวลากับสิ่งที่คนเจอจริง (external validation ของ 6.1)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.paths import DATA, GOLD

EXT = DATA / "external"
RAIN_BINS = [-1, 0.1, 1.0, np.inf]          # มม./ชม.: แห้ง ≤0.1, ปรอย 0.1–1, หนัก >1
RAIN_LABELS = ["dry", "light", "heavy"]


def rain_cat(mm: pd.Series) -> pd.Series:
    return pd.cut(mm, RAIN_BINS, labels=RAIN_LABELS)


def load_weather(path: Path = EXT / "weather_hourly.csv") -> pd.DataFrame:
    return pd.read_csv(path, dtype={"camera_id": str, "date": str})


def rain_panel(gold: Path = GOLD, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    w = load_weather() if weather is None else weather
    ix = pd.read_parquet(gold / "index_cal_hourly.parquet")
    ix = ix.assign(camera_id=ix["camera_id"].astype(str), date=ix["date"].astype(str))
    d = ix.merge(w[["camera_id", "date", "hour", "precip_mm", "temp_c", "cloud_pct"]],
                 on=["camera_id", "date", "hour"], how="left")
    d = d[d["valid"] & ~d["in_reference"] & (d["idx_cal"] > 0)].copy()
    d["daytype"] = np.where(pd.to_datetime(d["date"]).dt.dayofweek >= 5, "weekend", "weekday")
    d["rain"] = rain_cat(d["precip_mm"])
    d["log_idx"] = np.log(d["idx_cal"] / 100)
    d["slot"] = d["date"] + "_" + d["hour"].astype(str)
    return d


def rain_effect(d: pd.DataFrame) -> pd.DataFrame:
    """ผลของฝนต่อดัชนี (% เทียบชั่วโมงแห้ง) 2 แบบ: ไม่มี / มี FE วัน"""
    import statsmodels.formula.api as smf
    groups = np.column_stack([pd.factorize(d["camera_id"])[0], pd.factorize(d["slot"])[0]])
    base = "log_idx ~ C(rain, Treatment('dry')) + C(camera_id) + C(hour):C(daytype)"
    rows = []
    for name, f in [("FE กล้อง + ชั่วโมง×ประเภทวัน", base), ("+ FE วัน", base + " + C(date)")]:
        m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": groups})
        for lvl in RAIN_LABELS[1:]:
            key = f"C(rain, Treatment('dry'))[T.{lvl}]"
            b, se = m.params[key], m.bse[key]
            rows.append({"model": name, "rain": lvl, "effect_pct": 100 * (np.exp(b) - 1),
                         "ci_lo": 100 * (np.exp(b - 1.96 * se) - 1), "ci_hi": 100 * (np.exp(b + 1.96 * se) - 1),
                         "p": m.pvalues[key], "n_rows": int(m.nobs),
                         "n_slots": int(d.loc[d["rain"] == lvl, "slot"].nunique())})
    return pd.DataFrame(rows)


def rain_undercount(weather: pd.DataFrame | None = None, thr: float | None = None) -> pd.DataFrame:
    """bias YOLO แยกตามฝน บนชุดจูนเท่านั้น (ใช้ calibrate.evaluate) · คืน (summary, k ต่อกลุ่มฝน)"""
    from bkk_traffic.calibrate import evaluate as ev
    from bkk_traffic.calibrate import labels as lab
    from bkk_traffic import config
    thr = float(config.load()["thresholds"]["car"]) if thr is None else thr  # = threshold ที่ gold ใช้ (เดิม fix 0.25)
    w = load_weather() if weather is None else weather
    tab = lab.table()
    tune = tab[(tab["split"] == "tune") & tab["labeled"]]
    boxes = ev.pred_boxes(tune[["camera_id", "file"]])
    df = ev.per_image(tune, boxes, ev.truth_points(), thr)
    df["camera_id"] = df["camera_id"].astype(str)
    df["date"] = pd.to_datetime(df["file"].str.extract(r"_(\d{8})_\d{6}")[0]).dt.strftime("%Y-%m-%d")
    df = df.merge(w[["camera_id", "date", "hour", "precip_mm"]], on=["camera_id", "date", "hour"], how="left")
    df["rain"] = rain_cat(df["precip_mm"])
    return ev.summarize(df, ["rain"]), ev.factors(df, "rain"), df


# ---------- 6.2 / 6.3 ระดับกล้อง ----------
def camera_table(cfg: dict, gold: Path = GOLD, k_clusters: int = 3) -> pd.DataFrame:
    from bkk_traffic.index import analysis as an
    from bkk_traffic.paths import RAW
    from bkk_traffic.scrape import traffy
    info = pd.read_csv(RAW / "cctv_info.csv", dtype={"camera_id": str})
    h = pd.read_parquet(gold / "hourly_cal.parquet").assign(camera_id=lambda d: d["camera_id"].astype(str),
                                                            date=lambda d: d["date"].astype(str))
    ix = (pd.read_parquet(gold / "index_cal_hourly.parquet").rename(columns={"idx_cal": "idx"})
          .assign(camera_id=lambda d: d["camera_id"].astype(str), date=lambda d: d["date"].astype(str)))
    prof = an.camera_profiles(h, cfg)
    _, labels = an.cluster_profiles(prof, ks=[k_clusters])
    per, _ = an.weekend_effect(ix)
    out = info[["camera_id", "latitude", "longitude"]].copy()
    out["dist_center_km"] = an.haversine_km(out["latitude"], out["longitude"])
    out = out.set_index("camera_id")
    out["level"] = h[h["n_detected"] >= cfg["index"]["min_images_hour"]].groupby("camera_id")["mean_4wheel_cal"].mean()
    out["we_ratio"] = per.set_index("camera_id")["ratio"]
    out["am_peak"] = prof[[7, 8]].mean(axis=1)
    out["pm_peak"] = prof[[17, 18]].mean(axis=1)
    out["cluster"] = labels[k_clusters]
    poi = pd.read_csv(EXT / "camera_poi.csv", dtype={"camera_id": str}).set_index("camera_id")
    out["log_poi"] = np.log(poi["poi_total"])
    out["station_km"] = poi["station_m"] / 1000
    for c in [c for c in poi.columns if c.startswith("share_")]:
        out[c] = poi[c]
    tf = traffy.load_camera(info).set_index("camera_id")
    out["traffy_all"] = tf["n_all"]
    out["traffy_traffic"] = tf["n_traffic_related"]
    return out.reset_index()


AREA_X = ["log_poi", "station_km", "share_food_and_drink", "share_shopping", "share_services_and_business",
          "share_lifestyle_services", "share_education", "share_health_care", "share_community_and_government",
          "share_cultural_and_historic", "share_lodging", "share_travel_and_transportation"]
CAM_Y = ["we_ratio", "level", "am_peak", "pm_peak"]


def poi_correlations(t: pd.DataFrame, ys=CAM_Y, xs=AREA_X) -> pd.DataFrame:
    from scipy.stats import spearmanr
    from statsmodels.stats.multitest import multipletests
    rows = []
    for y in ys:
        for x in xs:
            d = t[[x, y]].dropna()
            r, p = spearmanr(d[x], d[y])
            rows.append({"y": y, "x": x, "n": len(d), "rho": r, "p": p})
    out = pd.DataFrame(rows)
    out["p_bh"] = multipletests(out["p"], method="fdr_bh")[1]
    return out.sort_values("p").reset_index(drop=True)


def poi_partial(t: pd.DataFrame, y: str, xs, controls=("dist_center_km", "log_poi")) -> pd.DataFrame:
    """rank(y) ~ rank(x) + rank(ระยะจากใจกลาง) + rank(log POI) · SE HC1"""
    import statsmodels.formula.api as smf
    from scipy.stats import rankdata
    rows = []
    for x in xs:
        cols = list(dict.fromkeys([y, x, *controls]))
        d = t[cols].dropna()
        r = pd.DataFrame({c: rankdata(d[c]) / len(d) for c in cols})
        rhs = " + ".join([x] + [c for c in controls if c != x])
        m = smf.ols(f"{y} ~ {rhs}", r).fit(cov_type="HC1")
        rows.append({"y": y, "x": x, "beta_rank": m.params[x], "ci_lo": m.conf_int().loc[x, 0],
                     "ci_hi": m.conf_int().loc[x, 1], "p": m.pvalues[x], "n": int(m.nobs)})
    return pd.DataFrame(rows)


def flood_vs_rain(weather: pd.DataFrame | None = None, hours=(7, 21), window: int = 3):
    """คืน (ผลโมเดล dict, ตารางรายวัน) · ตัดชั่วโมงที่ Traffy น่าจะล่ม (traffy.gap_hours)"""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from bkk_traffic.scrape import traffy
    w = load_weather() if weather is None else weather
    c = traffy.load_city()
    c["gap"] = traffy.gap_hours(c)
    r = w.groupby(["date", "hour"])["precip_mm"].mean().reset_index()
    c = c.merge(r, on=["date", "hour"], how="left")
    # ฝนสะสม window ชม. ก่อนชั่วโมงนั้น (ไม่รวมชั่วโมงเดียวกัน: คนแจ้งหลังเจอน้ำขัง)
    c["rain_prev"] = c.groupby("date")["precip_mm"].transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
    d = c[c["hour"].between(*hours) & ~c["gap"] & (c["n_all"] > 0)].dropna(subset=["rain_prev"])
    m = smf.glm("n_flood ~ rain_prev + C(hour)", d, family=sm.families.Poisson(),
                offset=np.log(d["n_all"])).fit(cov_type="HC1")
    b, se = m.params["rain_prev"], m.bse["rain_prev"]
    res = {"rr_per_mm": float(np.exp(b)), "ci_lo": float(np.exp(b - 1.96 * se)), "ci_hi": float(np.exp(b + 1.96 * se)),
           "p": float(m.pvalues["rain_prev"]), "n_hours": int(m.nobs), "n_gap_hours": int(c["gap"].sum())}
    day = (c[~c["gap"]].groupby("date")
           .agg(n_all=("n_all", "sum"), n_flood=("n_flood", "sum"), n_traffic=("n_traffic", "sum"),
                rain_mm_h=("precip_mm", "mean"))
           .assign(flood_share=lambda x: x["n_flood"] / x["n_all"], traffic_share=lambda x: x["n_traffic"] / x["n_all"]))
    return res, day.reset_index()
