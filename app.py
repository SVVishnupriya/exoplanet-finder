"""Kepler Exoplanet Finder — Deep Space Observatory Streamlit Web App."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.astro_assistant import answer_astro_question
from src.inference import (
    compute_threshold_metrics,
    load_model,
    load_validation_metrics,
    predict_star,
)
from src.phase_folding import (
    build_demo_star,
    fetch_kepler_lightcurve_online,
    list_cached_stars,
    load_cached_star,
    load_koi_catalog,
    normalize_kepid,
    parse_uploaded_csv,
)
from src.reporting import export_report_json, export_report_markdown

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pt"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
CACHE_DIR = BASE_DIR / "data" / "star_cache"
SPLITS_CSV = BASE_DIR / "data" / "splits.csv"
SAMPLE_CSV = BASE_DIR / "data" / "koi_sample.csv"

st.set_page_config(
    page_title="Kepler Exoplanet Finder",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OBSERVATORY_CSS = """
<style>
    .stApp {
        background: radial-gradient(ellipse at 20% 10%, rgba(34, 211, 238, 0.08) 0%, transparent 45%),
                    radial-gradient(ellipse at 85% 80%, rgba(251, 191, 36, 0.05) 0%, transparent 45%),
                    linear-gradient(160deg, #070B14 0%, #0A1020 55%, #0D1526 100%) !important;
        color: #E2E8F0;
    }
    [data-testid="stHeader"],
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: transparent !important;
    }
    [data-testid="stMainBlockContainer"] {
        position: relative;
        z-index: 2;
    }

    /* GPU-accelerated deep-space parallax starfield */
    .obs-starfield {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }
    .obs-stars-1,
    .obs-stars-2,
    .obs-stars-3 {
        position: absolute;
        inset: -140px;
        will-change: transform, opacity;
        background-repeat: repeat;
    }
    .obs-stars-1 {
        background-image:
            radial-gradient(2px 2px at 24px 36px, #E2E8F0 0%, rgba(226, 232, 240, 0.6) 45%, transparent 100%),
            radial-gradient(2px 2px at 110px 140px, #7DD3FC 0%, rgba(125, 211, 252, 0.55) 45%, transparent 100%),
            radial-gradient(2.5px 2.5px at 210px 75px, #FDE68A 0%, rgba(253, 230, 138, 0.5) 45%, transparent 100%),
            radial-gradient(1.5px 1.5px at 275px 195px, #E2E8F0 0%, rgba(226, 232, 240, 0.5) 50%, transparent 100%),
            radial-gradient(2px 2px at 160px 215px, #7DD3FC 0%, rgba(125, 211, 252, 0.45) 45%, transparent 100%);
        background-size: 300px 240px;
        opacity: 0.68;
    }
    .obs-stars-2 {
        background-image:
            radial-gradient(2.5px 2.5px at 60px 90px, #7DD3FC 0%, rgba(125, 211, 252, 0.65) 40%, transparent 100%),
            radial-gradient(2px 2px at 175px 40px, #E2E8F0 0%, rgba(226, 232, 240, 0.65) 45%, transparent 100%),
            radial-gradient(2.5px 2.5px at 260px 165px, #FDE68A 0%, rgba(253, 230, 138, 0.55) 40%, transparent 100%),
            radial-gradient(2px 2px at 330px 220px, #E2E8F0 0%, rgba(226, 232, 240, 0.55) 45%, transparent 100%);
        background-size: 360px 270px;
        opacity: 0.55;
    }
    .obs-stars-3 {
        background-image:
            radial-gradient(3px 3px at 90px 130px, #E2E8F0 0%, rgba(226, 232, 240, 0.5) 40%, transparent 100%),
            radial-gradient(2.5px 2.5px at 240px 55px, #7DD3FC 0%, rgba(125, 211, 252, 0.5) 40%, transparent 100%),
            radial-gradient(2px 2px at 380px 260px, #FDE68A 0%, rgba(253, 230, 138, 0.45) 40%, transparent 100%);
        background-size: 440px 320px;
        opacity: 0.48;
    }

    @keyframes obs-drift-slow {
        0% { transform: translate3d(0, 0, 0); }
        50% { transform: translate3d(-48px, -34px, 0); }
        100% { transform: translate3d(0, 0, 0); }
    }
    @keyframes obs-drift-mid {
        0% { transform: translate3d(0, 0, 0); }
        50% { transform: translate3d(38px, -50px, 0); }
        100% { transform: translate3d(0, 0, 0); }
    }
    @keyframes obs-twinkle {
        0%, 100% { opacity: 0.35; }
        50% { opacity: 0.72; }
    }
    @keyframes obs-pulse-dot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.45; transform: scale(0.82); }
    }

    @media (prefers-reduced-motion: no-preference) {
        .obs-stars-1 { animation: obs-drift-slow 110s linear infinite; }
        .obs-stars-2 { animation: obs-drift-mid 85s linear infinite, obs-twinkle 6s ease-in-out infinite; }
        .obs-stars-3 { animation: obs-drift-slow 65s linear infinite reverse; }
        .obs-pulse-dot { animation: obs-pulse-dot 2.4s ease-in-out infinite; }
    }

    .obs-header {
        background: rgba(19, 26, 43, 0.84);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(34, 211, 238, 0.22);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 18px;
    }
    .obs-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .obs-subtitle {
        font-size: 0.9rem;
        color: #94A3B8;
        margin-top: 4px;
    }
    .obs-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 10px;
    }
    .obs-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.20);
        background-color: rgba(15, 23, 42, 0.80);
        color: #CBD5E1;
    }
    .obs-badge-cyan {
        border-color: rgba(34, 211, 238, 0.45);
        color: #22D3EE;
        background-color: rgba(34, 211, 238, 0.10);
    }
    .obs-badge-amber {
        border-color: rgba(245, 158, 11, 0.45);
        color: #FBBF24;
        background-color: rgba(245, 158, 11, 0.10);
    }
    .obs-pulse-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #22D3EE;
        box-shadow: 0 0 8px rgba(34, 211, 238, 0.75);
        display: inline-block;
    }
    .obs-card {
        background: rgba(19, 26, 43, 0.84);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-sizing: border-box;
        overflow: hidden;
    }
    [data-testid="stExpander"],
    [data-testid="stChatMessage"] {
        background: rgba(19, 26, 43, 0.84);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
    }
    .stButton > button,
    .stDownloadButton > button {
        transition: border-color 180ms ease, box-shadow 180ms ease, background-color 180ms ease, transform 180ms ease;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: rgba(34, 211, 238, 0.55);
        box-shadow: 0 0 12px rgba(34, 211, 238, 0.18);
    }
    .obs-param-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
        gap: 10px 12px;
        margin-top: 12px;
    }
    .obs-param-item {
        min-width: 0;
        overflow-wrap: anywhere;
    }
    .obs-metric-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 3px;
        line-height: 1.25;
    }
    .obs-metric-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .obs-conf-bar-bg {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background-color: #1E293B;
        overflow: hidden;
        margin-top: 8px;
        margin-bottom: 6px;
    }
    .obs-conf-bar-fill-cyan {
        height: 100%;
        background: linear-gradient(90deg, #06B6D4, #22D3EE);
    }
    .obs-conf-bar-fill-amber {
        height: 100%;
        background: linear-gradient(90deg, #D97706, #FBBF24);
    }
</style>
"""
st.markdown(OBSERVATORY_CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="obs-starfield"><div class="obs-stars-1"></div><div class="obs-stars-2"></div><div class="obs-stars-3"></div></div>',
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cached_model(model_path_str: str, mtime: float) -> Any:
    return load_model(model_path_str)


@st.cache_data
def get_catalog(splits_csv: str, sample_csv: str) -> pd.DataFrame:
    return load_koi_catalog(splits_csv, sample_csv)


def _apply_obs_chart_layout(
    fig: go.Figure,
    title: str,
    x_title: str,
    y_title: str = "Normalized Flux",
    height: int = 270,
    x_range: Optional[List[float]] = None,
) -> go.Figure:
    """Apply consistent dark-mode observatory styling to a standalone Plotly figure."""
    xaxis_cfg: Dict[str, Any] = dict(
        title=x_title,
        gridcolor="rgba(148,163,184,0.12)",
        zerolinecolor="rgba(148,163,184,0.22)",
        title_standoff=6,
    )
    if x_range is not None:
        xaxis_cfg["range"] = x_range

    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#E2E8F0"), x=0.01, y=0.95),
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(19, 26, 43, 0.84)",
        plot_bgcolor="rgba(15, 22, 38, 0.72)",
        margin=dict(t=40, b=45, l=45, r=20),
        showlegend=False,
        font=dict(color="#CBD5E1", size=11),
        xaxis=xaxis_cfg,
        yaxis=dict(
            title=y_title,
            gridcolor="rgba(148,163,184,0.12)",
            zerolinecolor="rgba(148,163,184,0.22)",
        ),
    )
    return fig


def build_raw_figure(star_data: Dict[str, Any], title_prefix: str = "") -> Optional[go.Figure]:
    """Build the raw/flattened light curve figure if time/flux arrays are available."""
    if star_data.get("time") is None or star_data.get("flux") is None:
        return None
    t_arr = np.asarray(star_data["time"])
    f_arr = np.asarray(star_data["flux"])
    if len(t_arr) > 3500:
        step = max(1, len(t_arr) // 3500)
        t_arr = t_arr[::step]
        f_arr = f_arr[::step]
    fig = go.Figure(
        go.Scattergl(
            x=t_arr,
            y=f_arr,
            mode="markers",
            marker=dict(size=3, color="#38BDF8", opacity=0.65),
            name="Normalized Flux",
        )
    )
    return _apply_obs_chart_layout(
        fig,
        title=f"{title_prefix}Raw / Flattened Light Curve",
        x_title="Time (BKJD / Days)",
        y_title="Relative Flux",
        height=240,
    )


def build_global_figure(star_data: Dict[str, Any], title_prefix: str = "") -> go.Figure:
    """Build the 201-bin Global Folded Phase View strictly clamped to [-0.5, 0.5]."""
    g_x = np.asarray(star_data["global_phase_grid"])
    g_y = np.asarray(star_data["global_view"])
    fig = go.Figure(
        go.Scatter(
            x=g_x,
            y=g_y,
            mode="lines+markers",
            line=dict(color="#22D3EE", width=1.8),
            marker=dict(size=3, color="#22D3EE"),
            name="Global View (201)",
        )
    )
    return _apply_obs_chart_layout(
        fig,
        title=f"{title_prefix}Global Folded Phase View (201 Bins)",
        x_title="Orbital Phase",
        height=270,
        x_range=[-0.5, 0.5],
    )


def build_local_figure(star_data: Dict[str, Any], title_prefix: str = "") -> go.Figure:
    """Build the 61-bin Local Transit-Zoomed View with shaded transit window."""
    l_x = np.asarray(star_data["local_phase_grid"])
    l_y = np.asarray(star_data["local_view"])
    fig = go.Figure(
        go.Scatter(
            x=l_x,
            y=l_y,
            mode="lines+markers",
            line=dict(color="#FBBF24", width=2.2),
            marker=dict(size=4, color="#FBBF24"),
            name="Local View (61)",
        )
    )

    period = star_data.get("koi_period")
    dur = star_data.get("koi_duration")
    if period and dur and period > 0 and dur > 0:
        half_transit_phase = ((dur / 24.0) / period) / 2.0
    else:
        half_transit_phase = float(star_data.get("half_win", 0.05)) * 0.4

    fig.add_vrect(
        x0=-half_transit_phase,
        x1=half_transit_phase,
        fillcolor="rgba(34, 211, 238, 0.14)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(34, 211, 238, 0.55)",
    )
    return _apply_obs_chart_layout(
        fig,
        title=f"{title_prefix}Local Transit-Zoomed View (61 Bins)",
        x_title="Local Phase (Transit Centered at 0.0)",
        height=270,
        x_range=[float(l_x.min()), float(l_x.max())] if len(l_x) > 0 else None,
    )


def render_lightcurve_panels(star_data: Dict[str, Any], title_prefix: str = "", key_prefix: str = "main") -> None:
    """Render raw/cache status, Global 201-bin chart, and Local 61-bin chart cleanly."""
    raw_fig = build_raw_figure(star_data, title_prefix=title_prefix)
    if raw_fig is not None:
        st.plotly_chart(raw_fig, use_container_width=True, key=f"{key_prefix}_raw")
    else:
        st.caption(
            f"**{title_prefix}Raw Light Curve:** Cached `.npz` stores pre-binned 201 & 61 views only. "
            "Upload a CSV or fetch online via `lightkurve` to inspect raw cadences."
        )

    st.plotly_chart(
        build_global_figure(star_data, title_prefix=title_prefix),
        use_container_width=True,
        key=f"{key_prefix}_global",
    )
    st.plotly_chart(
        build_local_figure(star_data, title_prefix=title_prefix),
        use_container_width=True,
        key=f"{key_prefix}_local",
    )


def render_prediction_strip(star_data: Dict[str, Any], pred: Dict[str, Any]) -> None:
    """Render the prediction summary strip and key KOI parameters."""
    prob_c = float(pred["prob_confirmed"])
    prob_fp = float(pred["prob_false_positive"])
    is_planet = pred["predicted_label"] == "CONFIRMED PLANET"
    bar_class = "obs-conf-bar-fill-cyan" if is_planet else "obs-conf-bar-fill-amber"
    accent_color = "#22D3EE" if is_planet else "#FBBF24"
    pct_width = int(round((prob_c if is_planet else prob_fp) * 100))

    period = star_data.get("koi_period")
    epoch = star_data.get("koi_time0bk")
    dur = star_data.get("koi_duration")
    disp = star_data.get("koi_disposition", "UNKNOWN")

    st.markdown(
        f"""
        <div class="obs-card">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px 16px;">
                <div style="flex:1 1 180px; min-width:0;">
                    <div class="obs-metric-label">Model Classification ({pred['inference_source']})</div>
                    <div class="obs-metric-val" style="color:{accent_color};">{pred['predicted_label']}</div>
                </div>
                <div style="flex:0 1 auto;">
                    <div class="obs-metric-label">Confirmed Planet vs False Positive</div>
                    <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC;">
                        <span style="color:#22D3EE;">{prob_c:.1%}</span> &nbsp;|&nbsp;
                        <span style="color:#FBBF24;">{prob_fp:.1%}</span>
                    </div>
                </div>
            </div>
            <div class="obs-conf-bar-bg">
                <div class="{bar_class}" style="width:{pct_width}%;"></div>
            </div>
            <div class="obs-param-grid">
                <div class="obs-param-item"><div class="obs-metric-label">Target</div><div style="font-weight:600;">{star_data.get('kepoi_name', 'N/A')}</div></div>
                <div class="obs-param-item"><div class="obs-metric-label">Period (d)</div><div style="font-weight:600;">{f'{period:.4f}' if period else 'N/A'}</div></div>
                <div class="obs-param-item"><div class="obs-metric-label">Epoch (BKJD)</div><div style="font-weight:600;">{f'{epoch:.3f}' if epoch else 'N/A'}</div></div>
                <div class="obs-param-item"><div class="obs-metric-label">Duration (hr)</div><div style="font-weight:600;">{f'{dur:.2f}' if dur else 'N/A'}</div></div>
            </div>
            <div style="margin-top:10px; font-size:0.78rem; color:#94A3B8; overflow-wrap:anywhere;">
                Catalog Disposition: <code>{disp}</code> &nbsp;•&nbsp; Source: {star_data.get('source_note', 'N/A')}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def resolve_preset_target(preset_label: str, catalog_df: pd.DataFrame) -> Dict[str, Any]:
    """Load a target from a quick preset label."""
    if preset_label == "Demo: Confirmed Planet (U-shaped)":
        return build_demo_star("confirmed")
    if preset_label == "Demo: False Positive EB (V-shaped)":
        return build_demo_star("false_positive")

    kepid = normalize_kepid(preset_label)
    if kepid is not None:
        cached = load_cached_star(kepid, str(CACHE_DIR), catalog_df)
        if cached is not None:
            return cached
    return build_demo_star("confirmed")


# ---------------------------------------------------------------------------
# Load resources & build top header bar
# ---------------------------------------------------------------------------
model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
model, model_status = get_cached_model(str(MODEL_PATH), model_mtime)
catalog_df = get_catalog(str(SPLITS_CSV), str(SAMPLE_CSV))
cached_kepids = list_cached_stars(str(CACHE_DIR))
val_metrics = load_validation_metrics(str(METRICS_PATH))

preset_options: List[str] = [f"Cached KIC {k}" for k in cached_kepids] + [
    "Demo: Confirmed Planet (U-shaped)",
    "Demo: False Positive EB (V-shaped)",
]

model_badge_cls = "obs-badge-cyan" if model_status["loaded"] else "obs-badge-amber"
model_badge_dot = '<span class="obs-pulse-dot"></span>' if model_status["loaded"] else ""
model_badge_txt = (
    f"{model_badge_dot}Model: models/best_model.pt (ExoplanetDualCNN Active)"
    if model_status["loaded"]
    else "Model: Heuristic Fallback (best_model.pt missing)"
)
cache_badge_txt = f"Cache: {len(cached_kepids)} .npz stars | Catalog: {len(catalog_df)} KOIs"
llm_configured = bool(
    os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or os.environ.get("OPENAI_API_KEY")
)
ai_badge_txt = "Astro AI: Live LLM Key" if llm_configured else "Astro AI: Grounded Offline Mode"

hdr_left, hdr_right = st.columns([3, 1.4])
with hdr_left:
    st.markdown(
        f"""
        <div class="obs-header">
            <div class="obs-title">🪐 Kepler Exoplanet Finder</div>
            <div class="obs-subtitle">Dual-View 1D CNN Transit Inspector &amp; Grounded Astronomy Copilot</div>
            <div class="obs-badge-row">
                <span class="obs-badge {model_badge_cls}">{model_badge_txt}</span>
                <span class="obs-badge">{cache_badge_txt}</span>
                <span class="obs-badge">{ai_badge_txt}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    selected_preset = st.selectbox("Quick Preset Target", preset_options, index=0)
    compare_mode = st.toggle("Compare Mode (Side-by-Side)", value=False)

if not model_status["loaded"]:
    st.info(model_status["message"])

# ---------------------------------------------------------------------------
# Sidebar / Top Controls: Threshold Slider & Validation Metrics
# ---------------------------------------------------------------------------
with st.expander("Classification Threshold & Validation Calibration", expanded=False):
    th_col1, th_col2 = st.columns([1.2, 2])
    with th_col1:
        threshold = st.slider(
            "Confirmed Planet Cutoff",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )
    with th_col2:
        th_info = compute_threshold_metrics(val_metrics, threshold)
        if th_info["available"]:
            st.markdown(
                f"**Validation Metrics @ {threshold:.2f}:** "
                f"Precision = `{th_info['precision']}` | Recall = `{th_info['recall']}` | F1 = `{th_info['f1']}`\n\n"
                f"_{th_info['note']}_"
            )
        else:
            st.markdown(f"_{th_info['note']}_")

# ---------------------------------------------------------------------------
# Main Workspace: Two-Column Layout (Transit Inspector | Astro AI Copilot)
# ---------------------------------------------------------------------------
if "qa_history" not in st.session_state:
    st.session_state["qa_history"] = []

main_col, copilot_col = st.columns([1.85, 1.0], gap="large")

with main_col:
    st.subheader("Transit Inspector")

    in_mode = st.radio(
        "Target Source",
        ["Quick Preset / Cached .npz", "Enter Kepler ID (KIC)", "Upload Light-Curve CSV"],
        horizontal=True,
    )

    active_star: Optional[Dict[str, Any]] = None

    if in_mode == "Quick Preset / Cached .npz":
        active_star = resolve_preset_target(selected_preset, catalog_df)

    elif in_mode == "Enter Kepler ID (KIC)":
        kic_c1, kic_c2, kic_c3, kic_c4 = st.columns([1.3, 1, 1, 1])
        with kic_c1:
            kic_text = st.text_input("Kepler ID", value="KIC 9674564")
        with kic_c2:
            period_in = st.number_input("Period (d)", min_value=0.1, value=6.8737, step=0.1)
        with kic_c3:
            epoch_in = st.number_input("Epoch (BKJD)", value=132.4528, step=0.5)
        with kic_c4:
            dur_in = st.number_input("Duration (hr)", min_value=0.1, value=3.54, step=0.2)

        parsed_kic = normalize_kepid(kic_text)
        if parsed_kic is not None:
            cached = load_cached_star(parsed_kic, str(CACHE_DIR), catalog_df)
            if cached is not None:
                active_star = cached
            else:
                st.warning(
                    f"`data/star_cache/kic_{parsed_kic}.npz` was not found locally. "
                    "You can fetch it online via `lightkurve` or switch to a Cached Demo target."
                )
                fetch_col, demo_col = st.columns(2)
                if fetch_col.button("Fetch Online via Lightkurve"):
                    with st.spinner(f"Downloading KIC {parsed_kic} from MAST..."):
                        try:
                            active_star = fetch_kepler_lightcurve_online(
                                parsed_kic, period_in, epoch_in, dur_in
                            )
                            active_star.update(
                                {
                                    "kepid": parsed_kic,
                                    "kepoi_name": f"KIC {parsed_kic}",
                                    "koi_period": period_in,
                                    "koi_time0bk": epoch_in,
                                    "koi_duration": dur_in,
                                    "koi_disposition": "ONLINE FETCH",
                                }
                            )
                        except Exception as exc:
                            st.error(f"Online fetch failed: {exc}")
                if active_star is None:
                    active_star = build_demo_star("confirmed")
        else:
            st.error("Enter a valid numeric Kepler ID (e.g., `KIC 9674564`).")
            active_star = build_demo_star("confirmed")

    else:
        up_c1, up_c2, up_c3, up_c4 = st.columns([1.6, 1, 1, 1])
        with up_c1:
            uploaded = st.file_uploader("Upload CSV (time+flux, phase+flux, or global_view+local_view)", type=["csv"])
        with up_c2:
            up_period = st.number_input("Period (d)", min_value=0.1, value=10.0, key="up_p")
        with up_c3:
            up_epoch = st.number_input("Epoch (BKJD)", value=132.0, key="up_e")
        with up_c4:
            up_dur = st.number_input("Duration (hr)", min_value=0.1, value=3.0, key="up_d")

        if uploaded is not None:
            try:
                up_df = pd.read_csv(uploaded)
                parsed = parse_uploaded_csv(up_df, up_period, up_epoch, up_dur)
                active_star = {
                    **parsed,
                    "kepid": 0,
                    "kepoi_name": uploaded.name,
                    "koi_period": up_period,
                    "koi_time0bk": up_epoch,
                    "koi_duration": up_dur,
                    "koi_disposition": "USER UPLOAD",
                    "is_synthetic_demo": False,
                }
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV: {exc}")
                active_star = build_demo_star("confirmed")
        else:
            st.info("Upload a light-curve CSV above, or inspect the fallback demo target below.")
            active_star = build_demo_star("confirmed")

    assert active_star is not None
    primary_pred = predict_star(
        model,
        active_star["global_view"],
        active_star["local_view"],
        threshold=threshold,
    )

    if compare_mode:
        comp_preset = st.selectbox(
            "Compare Against Target B",
            preset_options,
            index=min(len(preset_options) - 1, 2),
        )
        star_b = resolve_preset_target(comp_preset, catalog_df)
        pred_b = predict_star(
            model,
            star_b["global_view"],
            star_b["local_view"],
            threshold=threshold,
        )

        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("#### Target A (Primary)")
            render_prediction_strip(active_star, primary_pred)
            render_lightcurve_panels(active_star, title_prefix="A: ", key_prefix="cmp_a")
        with c_b:
            st.markdown("#### Target B (Comparison)")
            render_prediction_strip(star_b, pred_b)
            render_lightcurve_panels(star_b, title_prefix="B: ", key_prefix="cmp_b")
    else:
        render_prediction_strip(active_star, primary_pred)
        render_lightcurve_panels(active_star, title_prefix="", key_prefix="main")

    # Exportable Report Buttons
    exp_col1, exp_col2 = st.columns(2)
    json_str = export_report_json(active_star, primary_pred, st.session_state["qa_history"])
    md_str = export_report_markdown(active_star, primary_pred, st.session_state["qa_history"])
    file_slug = str(active_star.get("kepid") or "target")

    exp_col1.download_button(
        label="Export Report (JSON)",
        data=json_str,
        file_name=f"exoplanet_report_{file_slug}.json",
        mime="application/json",
        use_container_width=True,
    )
    exp_col2.download_button(
        label="Export Report (Markdown)",
        data=md_str,
        file_name=f"exoplanet_report_{file_slug}.md",
        mime="text/markdown",
        use_container_width=True,
    )

with copilot_col:
    st.subheader("Astro AI Copilot")
    st.caption(
        "Grounded in the active star's metadata and view diagnostics. "
        "Separates general astrophysics from model estimates."
    )

    star_context: Dict[str, Any] = {
        "kepid": active_star.get("kepid"),
        "kepoi_name": active_star.get("kepoi_name"),
        "koi_period": active_star.get("koi_period"),
        "koi_time0bk": active_star.get("koi_time0bk"),
        "koi_duration": active_star.get("koi_duration"),
        "koi_disposition": active_star.get("koi_disposition"),
        "split": active_star.get("split"),
        "is_synthetic_demo": active_star.get("is_synthetic_demo", False),
        "source_note": active_star.get("source_note"),
        **primary_pred,
    }

    # Context-aware prompt chips
    chips = [
        "Explain this transit depth",
        "Why could this be a false positive?",
        "How does phase folding work?",
    ]
    chip_cols = st.columns(len(chips))
    queued_question: Optional[str] = None
    for idx, chip_text in enumerate(chips):
        if chip_cols[idx].button(chip_text, key=f"chip_{idx}", use_container_width=True):
            queued_question = chip_text

    p_str = f"{active_star['koi_period']:.4f} d" if active_star.get("koi_period") else "N/A"
    d_str = f"{active_star['koi_duration']:.2f} hr" if active_star.get("koi_duration") else "N/A"
    welcome_msg = (
        f"**Active Target:** `{active_star.get('kepoi_name', 'Unknown')}` "
        f"(KIC `{active_star.get('kepid', 'N/A')}`)  \n"
        f"**Parameters:** Period `{p_str}` • Duration `{d_str}`  \n"
        f"**Model Mode:** `{primary_pred['inference_source']}` → "
        f"**{primary_pred['predicted_label']}** (`P(Confirmed) = {primary_pred['prob_confirmed']:.1%}`).\n\n"
        "Ask a question below or click a prompt chip above to explore transit physics or false positives."
    )

    chat_box = st.container(height=360)
    with chat_box:
        with st.chat_message("assistant"):
            st.markdown(welcome_msg)
        for msg in st.session_state["qa_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_q = st.chat_input("Ask about transits, eclipsing binaries, or KOI parameters...")
    final_q = queued_question or user_q

    if final_q:
        st.session_state["qa_history"].append({"role": "user", "content": final_q})
        reply = answer_astro_question(final_q, star_context)
        st.session_state["qa_history"].append({"role": "assistant", "content": reply})
        st.rerun()

    if st.session_state["qa_history"]:
        if st.button("Clear Q&A History", use_container_width=True):
            st.session_state["qa_history"] = []
            st.rerun()
