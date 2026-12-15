"""Bangkok Traffic Activity Index — dashboard (ระยะ 7)

อ่านเฉพาะ app/snapshot/ (สร้างด้วย `python -m bkk_traffic.index.snapshot`) ไม่แตะ data/ หรือภาพ CCTV
    streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

SNAP = Path(__file__).parent / "snapshot"
CLUSTER_NAME = {0: "All-day / afternoon", 1: "Morning peak", 2: "Evening peak"}
PHASE_ORDER = ["day", "twilight", "night"]

st.set_page_config(page_title="Bangkok Traffic Activity Index", page_icon="🚦", layout="wide")


@st.cache_data
def load():
    t = {p.stem: pd.read_parquet(p) for p in SNAP.glob("*.parquet")}
    meta = json.loads((SNAP / "meta.json").read_text(encoding="utf-8"))
    gj = SNAP / "districts.geojson"
    shapes = json.loads(gj.read_text(encoding="utf-8")) if gj.exists() else None
    t["cameras"]["cluster_name"] = t["cameras"]["cluster"].map(CLUSTER_NAME).fillna("n/a")
    return t, meta, shapes


def day_label(d: str) -> str:
    return pd.Timestamp(d).strftime("%a %d %b")


def color_scale(v, lo=60.0, hi=140.0):
    """ดัชนี → สี (แดง = ต่ำกว่าปกติ, เทา = 100, น้ำเงิน = สูงกว่าปกติ) · NaN = เทาอ่อน"""
    out = []
    for x in np.asarray(v, dtype=float):
        if np.isnan(x):
            out.append([190, 190, 190, 120])
            continue
        s = float(np.clip((x - 100) / (hi - 100 if x >= 100 else 100 - lo), -1, 1))
        base, tgt = np.array([235, 235, 235]), (np.array([33, 102, 172]) if s > 0 else np.array([202, 0, 32]))
        out.append([*(base + abs(s) * (tgt - base)).astype(int).tolist(), 220])
    return out


T, META, SHAPES = load()
cams, ch = T["cameras"], T["camera_hourly"]
dates = sorted(ch["date"].unique())
ref = META["reference_dates"]
eb = META["error_budget"]

st.title("🚦 Bangkok Traffic Activity Index")
st.caption("Vehicle activity from 100 public BMA CCTV cameras (stills every 10 min, 06:00–21:00, 25–31 Aug 2026), "
           "counted with YOLO11 and calibrated against hand labels. Index = 100 × count ÷ same camera-hour "
           f"baseline on reference days ({', '.join(day_label(d) for d in ref)}).")

tab_map, tab_district, tab_cam, tab_quality = st.tabs(
    ["Overview map", "Districts", "Camera explorer", "Data quality & error budget"])

# ---------------------------------------------------------------- overview
with tab_map:
    cd = T["city_daily"]
    cols = st.columns(len(cd))
    for c_, (_, r) in zip(cols, cd.iterrows()):
        c_.metric(day_label(r["date"]), f"{r['idx']:.0f}",
                  help=f"95% CI {r['ci_lo']:.0f}–{r['ci_hi']:.0f} · {r['n_cameras']} cameras"
                       + (" · reference day" if r["in_reference"] else ""))

    left, right = st.columns([3, 2])
    with left:
        c1, c2 = st.columns([1, 2])
        d_sel = c1.selectbox("Day", dates, index=len(dates) - 2, format_func=day_label)
        h_sel = c2.slider("Hour", 6, 20, 8, format="%d:00")
        x = ch[(ch["date"] == d_sel) & (ch["hour"] == h_sel)].merge(cams, on="camera_id")
        x["color"] = color_scale(x["idx"])
        x["idx_txt"] = x["idx"].map(lambda v: "no data" if pd.isna(v) else f"{v:.0f}")
        x["radius"] = 120 + 25 * x["c"].fillna(0)
        layers = []
        if SHAPES:
            gd = T["group_daily"]
            dd = gd[(gd["level"] == "district") & (gd["date"] == d_sel)].set_index("group")["idx"]
            feats = []
            for f in SHAPES["features"]:
                v = dd.get(f["properties"]["district_en"], np.nan)
                col = color_scale([v])[0]
                col[3] = 70 if not np.isnan(v) else 25
                feats.append({**f, "properties": {**f["properties"], "fill": col,
                                                  "idx_txt": "too few cameras" if np.isnan(v) else f"{v:.0f}"}})
            layers.append(pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": feats},
                                    get_fill_color="properties.fill", get_line_color=[90, 90, 90, 120],
                                    line_width_min_pixels=1, pickable=False))
        layers.append(pdk.Layer("ScatterplotLayer", x, get_position=["longitude", "latitude"],
                                get_fill_color="color", get_radius="radius", get_line_color=[60, 60, 60],
                                line_width_min_pixels=1, stroked=True, pickable=True))
        st.pydeck_chart(pdk.Deck(
            layers=layers, map_style="light",
            initial_view_state=pdk.ViewState(latitude=13.765, longitude=100.54, zoom=10.6),
            tooltip={"html": "<b>{camera_id}</b> {location}<br/>{district_th} · {cluster_name}<br/>"
                             "index <b>{idx_txt}</b> · {c} veh/frame"}), height=520)
        st.caption("Dots = cameras (colour = hourly index, red below / blue above usual, size = vehicles per frame). "
                   "Shaded areas = daily district index (districts with ≥5 cameras). Grey = not enough images.")
    with right:
        cd2 = cd.assign(day=cd["date"].map(day_label),
                        kind=np.where(cd["in_reference"], "reference", "index"))
        bars = alt.Chart(cd2).mark_bar().encode(
            x=alt.X("day:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("idx:Q", title="City index (ref = 100)", scale=alt.Scale(domain=[0, 115])),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["reference", "index"], range=["#bbbbbb", "#2166ac"]),
                            legend=None),
            tooltip=["day", alt.Tooltip("idx:Q", format=".1f"), alt.Tooltip("ci_lo:Q", format=".1f"),
                     alt.Tooltip("ci_hi:Q", format=".1f"), "n_cameras"])
        err = alt.Chart(cd2).mark_errorbar().encode(x=alt.X("day:N", sort=None), y=alt.Y("ci_lo:Q", title="City index (ref = 100)"), y2="ci_hi:Q")
        rule = alt.Chart(pd.DataFrame({"y": [100]})).mark_rule(strokeDash=[4, 3], color="#666").encode(y="y:Q")
        st.altair_chart((bars + err + rule).properties(height=230, title="Daily city index · 95% CI (camera bootstrap)"),
                        width="stretch")

        hh = T["city_hourly"].assign(day=lambda d: d["date"].map(day_label))
        hh = hh[hh["reportable"]]
        hl = alt.Chart(hh).mark_line(point=True).encode(
            x=alt.X("hour:O", title="Hour", axis=alt.Axis(labelAngle=0)), y=alt.Y("idx:Q", title="Index", scale=alt.Scale(zero=False)),
            color=alt.Color("day:N", sort=[day_label(d) for d in dates], title=None),
            tooltip=["day", "hour", alt.Tooltip("idx:Q", format=".1f"), "n_cameras"])
        st.altair_chart(hl.properties(height=230, title="Hourly city index (hours with ≥50 cameras)"),
                        width="stretch")
    st.info("Weekend activity was **~16% lower** than weekdays (ratio 0.84, 95% CI 0.81–0.88). "
            "Seven days only: treat day-level comparisons as descriptive.")

# ---------------------------------------------------------------- districts
with tab_district:
    gd = T["group_daily"].assign(day=lambda d: d["date"].map(day_label))
    lvl = st.radio("Level", ["district", "zone"], horizontal=True,
                   format_func=lambda s: "District (≥5 cameras)" if s == "district" else "District group (BMA zone)")
    g = gd[gd["level"] == lvl]
    names = (g[["group", "name_th", "group_size"]].drop_duplicates().sort_values("group_size", ascending=False))
    pick = st.multiselect("Areas", names["group"], default=list(names["group"][:4]),
                          format_func=lambda n: f"{names.set_index('group').loc[n, 'name_th']} ({n}) · "
                                                f"{names.set_index('group').loc[n, 'group_size']} cams")
    g = g[g["group"].isin(pick)].assign(label=lambda d: d["name_th"] + " " + d["group"])
    base = alt.Chart(g).encode(x=alt.X("day:N", sort=[day_label(d) for d in dates], title=None, axis=alt.Axis(labelAngle=0)),
                               color=alt.Color("label:N", title=None))
    lines = base.mark_line(point=True).encode(
        y=alt.Y("idx:Q", title="Daily index", scale=alt.Scale(zero=False)),
        tooltip=["label", "day", alt.Tooltip("idx:Q", format=".1f"), alt.Tooltip("ci_lo:Q", format=".1f"),
                 alt.Tooltip("ci_hi:Q", format=".1f"), "n_cameras"])
    band = base.mark_area(opacity=0.12).encode(y="ci_lo:Q", y2="ci_hi:Q", color=alt.Color("label:N", legend=None))
    st.altair_chart((band + lines).properties(height=330), width="stretch")

    rain = T.get("rain_hourly")
    if rain is not None and len(rain):
        rd = rain.groupby("date")["precip_mm"].sum().reset_index().assign(day=lambda d: d["date"].map(day_label))
        rc = alt.Chart(rd).mark_bar(color="#4393c3").encode(
            x=alt.X("day:N", sort=[day_label(d) for d in dates], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("precip_mm:Q", title="Rain mm"),
            tooltip=["day", alt.Tooltip("precip_mm:Q", format=".1f")])
        st.altair_chart(rc.properties(height=160, title="Daily rain 06–21h (mm, average over cameras)"), width="stretch")
        st.caption("Rain: Open-Meteo ECMWF IFS (9 km grid). Heavy rain hours show ~5% lower activity "
                   "(−4.6%, 95% CI −9.5 to +0.4, day fixed effects) — a tendency, not significant.")

    wide = gd[gd["level"] == lvl].pivot_table(index=["name_th", "group", "group_size"], columns="date", values="idx")
    wide.columns = [day_label(c) for c in wide.columns]
    st.dataframe(wide.round(1).reset_index().rename(columns={"name_th": "Area", "group": "Name",
                                                             "group_size": "Cameras"}),
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------- camera explorer
with tab_cam:
    lab = cams.assign(lbl=lambda d: d["camera_id"] + " · " + d["location"] + " (" + d["district_th"].fillna("?") + ")")
    cid = st.selectbox("Camera", lab["camera_id"], format_func=dict(zip(lab["camera_id"], lab["lbl"])).get)
    info = cams.set_index("camera_id").loc[cid]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Vehicles / frame (calibrated)", f"{info['level']:.1f}")
    m2.metric("Profile cluster", info["cluster_name"])
    m3.metric("Weekend ÷ weekday", "n/a" if pd.isna(info["we_ratio"]) else f"{info['we_ratio']:.2f}",
              help="Significant after Benjamini–Hochberg (100 cameras)" if info["we_sig_bh"] else "Not significant after BH")
    m4.metric("Distance to Siam", f"{info['dist_center_km']:.1f} km")
    st.caption(f"{info['location_en']} · {info['location_detail']}")

    x = ch[ch["camera_id"] == cid].assign(day=lambda d: d["date"].map(day_label))
    sel = alt.selection_point(fields=["day"], bind="legend")
    v1 = alt.Chart(x).mark_line(point=True).encode(
        x=alt.X("hour:O", title="Hour", axis=alt.Axis(labelAngle=0)), y=alt.Y("c:Q", title="Vehicles / frame (calibrated)"),
        color=alt.Color("day:N", sort=[day_label(d) for d in dates], title=None),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.15)),
        tooltip=["day", "hour", "phase", alt.Tooltip("c:Q", format=".2f"), alt.Tooltip("idx:Q", format=".0f"),
                 "n_detected"]).add_params(sel)
    bl = (x[["hour", "b"]].drop_duplicates("hour"))
    v2 = alt.Chart(bl).mark_line(strokeDash=[5, 3], color="black").encode(x="hour:O", y="b:Q")
    st.altair_chart((v1 + v2).properties(height=330, title="Hourly counts · dashed = baseline (reference days)"),
                    width="stretch")

    cp = T["cluster_profiles"].assign(name=lambda d: d["cluster"].map(CLUSTER_NAME) + " (" + d["n_cameras"].astype(str) + ")")
    pc = alt.Chart(cp).mark_line(point=True).encode(
        x=alt.X("hour:O", title="Hour", axis=alt.Axis(labelAngle=0)), y=alt.Y("shape:Q", title="Relative to camera mean"),
        color=alt.Color("name:N", title=None),
        strokeWidth=alt.condition(alt.datum.cluster == int(info["cluster"]) if pd.notna(info["cluster"]) else
                                  alt.datum.cluster == -1, alt.value(4), alt.value(1.5)))
    st.altair_chart(pc.properties(height=250, title="Weekday profile clusters (k-means, k=3) · bold = this camera"),
                    width="stretch")
    st.caption("CCTV images are not published here (people and licence plates); only aggregated counts.")

# ---------------------------------------------------------------- quality & error budget
with tab_quality:
    c1, c2, c3 = st.columns(3)
    t = eb["test"]
    c1.metric("Held-out test bias (after k)", f"{t['bias_after_k']:.2f}", help=f"95% CI {t['ci_lo']}–{t['ci_hi']}, "
              f"{t['n_images']} test images · 1.00 = unbiased")
    c2.metric("Hand-labelled images", f"{eb['labels']['n_images']}",
              help=f"tune {eb['labels']['n_tune']} / test {eb['labels']['n_test']}")
    c3.metric("Detector threshold (4-wheel)", f"{eb['threshold_4wheel']}")

    k = pd.DataFrame([{"phase": p, **v} for p, v in eb["k"].items()])
    k["phase"] = pd.Categorical(k["phase"], PHASE_ORDER, ordered=True)
    kc = alt.Chart(k).encode(y=alt.Y("phase:N", sort=PHASE_ORDER, title=None))
    st.altair_chart((kc.mark_rule().encode(x=alt.X("ci_lo:Q", title="Correction factor k = true ÷ detected",
                                                   scale=alt.Scale(domain=[0.9, 1.9])), x2="ci_hi:Q")
                     + kc.mark_point(filled=True, size=90).encode(x="k:Q", tooltip=["phase", "k", "ci_lo", "ci_hi",
                                                                                   "n_images"]))
                    .properties(height=200, title="Undercount correction by light (95% CI, camera bootstrap)"),
                    width="stretch")
    st.markdown(
        "- **k cancels in the index** (same camera-hour on both sides) — it matters for levels (vehicles/frame), not the index.\n"
        "- Main index uncertainty: choice of reference days and which cameras are online, not the detector.\n"
        "- Motorcycles: recall 5–12% with COCO YOLO → **not reported**.\n"
        "- Parked vehicles (static ≥20 min) and boxes outside the road ROI are removed before counting.")

    cov = T["coverage"].assign(day=lambda d: d["date"].map(day_label))
    hm = alt.Chart(cov).mark_rect().encode(
        x=alt.X("day:N", sort=[day_label(d) for d in dates], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("camera_id:N", title="Camera", axis=None),
        color=alt.Color("n_usable:Q", title="Usable images", scale=alt.Scale(scheme="greys", domain=[60, 91])),
        tooltip=["camera_id", "day", "n_images", "n_usable"])
    st.altair_chart(hm.properties(height=420, title="Usable images per camera-day (max ~91)"),
                    width="stretch")
    st.caption("504 blank frames (camera fault) cluster in the 07:00–09:00 peak; 27 Aug ~07:20–08:50 lost 69 cameras. "
               "City index needs ≥50 cameras per hour; camera-day needs ≥12 of 15 hours.")

st.divider()
st.caption("Data: BMA traffic CCTV (public stills) · Open-Meteo · district boundaries © OpenStreetMap contributors, "
           "Overture Maps. Non-commercial personal project.")
