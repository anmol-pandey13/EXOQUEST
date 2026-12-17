"""ExoQuest dashboard: catalog disposition model + TESS light-curve replay."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fetch_tess import fetch_toi_table  # noqa: E402
from src.predict import load_model, predict_candidates  # noqa: E402
from src.replay_screen import screen_all  # noqa: E402
from src.transit_stream import normalize_lightcurve_frame  # noqa: E402

UI = ROOT / "app" / "ui"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
SNAPSHOT_PATH = ROOT / "data" / "report_snapshot.json"
LIBRARY = ROOT / "data" / "lightcurves" / "library"
MANIFEST = ROOT / "data" / "lightcurves" / "target_manifest.csv"
# Updates go to a separate file so the snapshot used in the report is never overwritten.
LATEST_PATH = ROOT / "data" / "raw" / "tess_toi_latest.csv"
CLASSES = ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]
PRESETS = {  # illustrative inputs: period, duration, depth, planet radius, star radius, temperature
    "Large planet, short orbit": (3.5, 2.8, 12000.0, 12.0, 1.1, 5900.0),
    "Small planet": (12.0, 3.0, 700.0, 2.4, 0.9, 5400.0),
    "Very deep, very short orbit": (0.8, 2.0, 40000.0, 28.0, 1.3, 6200.0),
}

st.set_page_config(page_title="ExoQuest", page_icon="🪐", layout="wide")

# Obsidian & Celestial Gold palette for all Plotly charts
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#F59E0B", "#38BDF8", "#94A3B8"]


def style(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151A23", font_color="#94A3B8",
                      title_font_color="#F8FAFC")
    return fig


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.is_file() else None


def show_html(html: str, height: int) -> None:
    components.html(html, height=height, scrolling=True)


@st.cache_data(show_spinner=False)
def replay_payload(frame: pd.DataFrame) -> str:
    out = screen_all(frame)
    nums = lambda a, d: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    return json.dumps({"t": nums(frame["time"], 4), "f": nums(frame["relative_flux"], 6),
                       "b": nums(out["baseline"], 6), "h": nums(out["threshold"], 6),
                       "d": nums(out["depth"], 0), "g": out["flag"].astype(int).tolist()})


def render_overview() -> None:
    show_html((UI / "hero.html").read_text(encoding="utf-8"), 900)
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    counts = pd.DataFrame({"Class": list(snap["classes"]), "Objects": list(snap["classes"].values())})
    st.plotly_chart(style(px.bar(counts, x="Class", y="Objects", text="Objects",
                                 title="Labelled objects used in this project")))
    st.info("ExoQuest has two separate parts. The classifier predicts catalogue labels from measured parameters. "
            "The replay screens real light curves for dips. Neither one confirms a planet.")
    with st.expander("Check for a catalogue update (needs internet, not needed for the demo)"):
        st.caption("A new download is saved as a separate file. The model and the figures shown here do not change.")
        if st.button("Check now"):
            try:
                fetch_toi_table(LATEST_PATH, timeout=20)
                st.success(f"Latest catalogue saved to {LATEST_PATH.name} ({len(pd.read_csv(LATEST_PATH)):,} rows).")
            except Exception as exc:
                st.warning(f"Update failed, the local data is unchanged. {exc}")


def render_replay() -> None:
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    records = manifest.to_dict("records")
    names = [f"{r['target_name']} (TIC {r['tic_id']})" for r in records]
    default = next((i for i, r in enumerate(records) if r["target_name"] == "TOI-102"), 0)
    st.markdown("Pick a star, press **Play** to replay its real TESS observations, or **Jump to next dip**.")
    choice = st.selectbox("TESS target", names, index=default)
    row = records[names.index(choice)]
    with st.expander("Or load your own light-curve CSV (time and flux columns)"):
        upload = st.file_uploader("Light-curve CSV", type=["csv"])
    try:
        if upload is not None:
            frame = normalize_lightcurve_frame(pd.read_csv(upload, comment="#"))
            st.caption(f"Source: uploaded file {upload.name}, {len(frame):,} observations.")
        else:
            path = LIBRARY / row["file_name"]
            if not path.is_file():
                st.error(f"Saved file {row['file_name']} is missing from data/lightcurves/library.")
                return
            frame = normalize_lightcurve_frame(pd.read_csv(path, comment="#"))
            st.caption(f"Source: saved MAST data, sector {row['sector']}, {len(frame):,} observations")
        with st.spinner("Screening the observations..."):
            payload = replay_payload(frame)
    except Exception as exc:
        st.error(f"Could not load this light curve: {exc}")
        return
    show_html((UI / "replay.html").read_text(encoding="utf-8").replace("__DATA__", payload), 820)
    with st.expander("How is a dip flagged?"):
        st.markdown("1. The **baseline** is the rolling median of earlier points (up to 101).\n"
                    "2. The **noise** is 1.4826 × the median absolute deviation of the residuals.\n"
                    "3. The **threshold** is 5 × noise, and at least 300 ppm.\n"
                    "4. A dip is flagged when the newest point and at least 2 of the last 5 are below it.\n\n"
                    "Transits shallower than the threshold are not flagged, even for confirmed planets.")


def render_model() -> None:
    metrics = get_metrics()
    if not metrics:
        st.warning("Model metrics file is missing.")
        return
    ev = metrics["evaluation_metrics"]
    a, b, c = st.columns(3)
    a.metric("Test accuracy", f"{ev['accuracy']:.2%}")
    b.metric("Test macro F1", f"{ev['macro_f1']:.2%}")
    c.metric("Selected model", metrics["best_model_name"])

    st.subheader("Try the model")
    preset = st.radio("Start from an example", list(PRESETS), horizontal=True)
    p = PRESETS[preset]
    with st.form("catalog_prediction"):
        cols = st.columns(3)
        labels = ["Orbital period (days)", "Transit duration (hours)", "Transit depth (ppm)",
                  "Planet radius (Earth radii)", "Star radius (Solar radii)", "Star temperature (K)"]
        v = [cols[i % 3].number_input(labels[i], min_value=0.05, value=p[i], key=f"{preset}{i}") for i in range(6)]
        submit = st.form_submit_button("Predict class", type="primary")
    if submit:
        try:
            row = pd.DataFrame([{"pl_orbper": v[0], "pl_trandurh": v[1], "pl_trandep": v[2], "pl_rade": v[3],
                "st_rad": v[4], "st_teff": v[5], "st_logg": 4.4, "pl_trandeperr1": np.nan,
                "pl_eqt": np.nan, "pl_insol": np.nan, "st_tmag": np.nan, "st_dist": np.nan}])
            result = predict_candidates(row, get_model()).iloc[0]
            st.success(f"Predicted class: **{result['predicted_disposition']}**")
            for name in CLASSES:
                prob = float(result[f"prob_{name.lower().replace(' ', '_')}"])
                st.progress(prob, text=f"{name.title()}: {prob:.1%}")
            st.caption("A model prediction with uncalibrated scores, not a confirmation.")
        except Exception as exc:
            st.error(f"Catalog model unavailable: {exc}")

    st.subheader("How well it performs")
    left, right = st.columns(2)
    cm = px.imshow(np.asarray(ev["confusion_matrix"]), x=CLASSES, y=CLASSES, text_auto=True,
                   color_continuous_scale=["#151A23", "#F59E0B"], labels={"x": "Predicted", "y": "Actual"}, title="Confusion matrix")
    cm.update_layout(coloraxis_showscale=False)
    left.plotly_chart(style(cm))
    rep = ev["classification_report"]
    per = pd.DataFrame([{"Class": k.title(), "Measure": m.title(), "Score (%)": round(100 * rep[k][m], 1)}
                        for k in CLASSES for m in ("precision", "recall", "f1-score")])
    right.plotly_chart(style(px.bar(per, x="Class", y="Score (%)", color="Measure", barmode="group", title="Score by class")))
    st.markdown("**Model comparison** (cross-validation on training data only)")
    table = pd.DataFrame(metrics["comparison_table"]).set_index("Model")
    st.dataframe((table.drop(columns="Fit Time (s)") * 100).round(2))
    st.caption("Gradient Boosting was chosen on macro F1, which counts all three classes equally. "
               "Random Forest has higher accuracy but recognises the smaller classes less well.")


def main() -> None:
    st.title("🪐 ExoQuest")
    overview, replay, model = st.tabs(["Overview", "TESS signal replay", "Catalog model & evaluation"])
    with overview:
        render_overview()
    with replay:
        render_replay()
    with model:
        render_model()


main()
