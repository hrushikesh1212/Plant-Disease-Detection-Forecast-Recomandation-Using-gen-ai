# modules/ui/components.py
"""
Streamlit UI components (panels) — API-driven, no hardcoded advice.

What this provides (import these in app_streamlit.py)
----------------------------------------------------
- sidebar_inputs() -> dict
- panel_diagnosis(image: bytes | None) -> dict
- panel_outlook(region_info: dict, crop: str, disease: str, days=7) -> dict
- panel_advice(label: str | None, confidence: float | None, region: str,
               season: str, stage: str, scores: dict) -> dict
- panel_history(save_payload: dict | None) -> None
- compute_scores_for(...)

Notes
-----
- CPU-only inference (per project NFR).
- Offline-first UX: weather panel shows source banner.
- Guardrails run inside the advice layer; blocked advice shows alerts.
- Color tokens kept local to avoid extra dependency on theming.py for now.
"""

from __future__ import annotations

from io import BytesIO
from typing import Dict, List, Optional, Tuple

import streamlit as st

# Core plumbing
from modules.core.config import get_settings
from modules.core import io as core_io

# Vision
from modules.vision import infer as v_infer

# Weather + signals
from modules.weather.client import get_weather
from modules.features.thresholds import get_bands
from modules.features.signals import disease_weather_risk, planting_window_score_for

# Advice
from modules.advice.compose import fallback_uncertain
from modules.advice.groq_client import compose_dynamic_advice

# Persistence
from modules.persistence.store import record_event, list_history, export_csv


# ---- local style tokens (colorblind-safe) ---- #
TOKENS = {
    "green": "#2e8540",
    "amber": "#b58900",
    "red": "#b03030",
    "muted": "#6b7280",
}


# ---- table renderer with pandas fallback ---- #
def _render_table(rows, columns):
    """Try pandas; fall back to markdown table if pandas blows up."""
    try:
        import pandas as pd  # local import; may fail if binary mismatch
        df = pd.DataFrame(rows)
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception as e:
        # Markdown fallback (no external deps)
        def esc(x): return str(x).replace("|", r"\|")
        header = "| " + " | ".join(columns) + " |"
        sep = "| " + " | ".join(["---"] * len(columns)) + " |"
        lines = [header, sep]
        for r in rows:
            lines.append("| " + " | ".join(esc(r.get(c, "")) for c in columns) + " |")
        st.markdown("\n".join(lines))
        st.caption(f"(Rendered without pandas due to: {e})")


# ---- small cache helpers ---- #

@st.cache_data(show_spinner=False)
def _load_regions_table() -> List[Dict]:
    """Load regions.csv as list of rows. Returns [] if file empty."""
    try:
        rows = core_io.load_csv("regions.csv")
        return rows or []
    except Exception:
        return []


@st.cache_resource(show_spinner=False)
def _get_model():
    """Load ONNX session once per process; may raise if model missing."""
    return v_infer.load_model()


@st.cache_data(show_spinner=False)
def _sanity_warnings() -> List[str]:
    try:
        return v_infer.sanity_check() or []
    except Exception:
        return []


# ---- UI components ---- #

def sidebar_inputs() -> Dict:
    """
    Region/Crop/Season/Stage pickers + image uploader.
    Regions drive lat/lon for weather; empty table handled gracefully.
    """
    s = get_settings()
    st.sidebar.header("Inputs")

    # Regions
    regions = _load_regions_table()
    region_names = [r.get("region_name") for r in regions if r.get("region_name")]
    if not region_names:
        st.sidebar.warning("No regions found in data/regions.csv — weather will require lat/lon to be provided elsewhere.")
        selected_region = st.sidebar.text_input("Region (free text)", value=s.default_region or "")
        lat = st.sidebar.number_input("Latitude", value=17.385, format="%.6f")
        lon = st.sidebar.number_input("Longitude", value=78.487, format="%.6f")
        tz = "Asia/Kolkata"
    else:
        default_idx = 0
        if s.default_region and s.default_region in region_names:
            default_idx = region_names.index(s.default_region)
        selected_region = st.sidebar.selectbox("Region", region_names, index=default_idx)
        match = next((r for r in regions if r.get("region_name") == selected_region), {})
        lat = float(match.get("lat") or 17.385)
        lon = float(match.get("lon") or 78.487)
        tz = match.get("timezone") or "Asia/Kolkata"

    # Crop/Season/Stage
    crop = st.sidebar.selectbox("Crop", ["tomato", "potato", "rice"])
    season = st.sidebar.selectbox("Season", ["kharif", "rabi", "summer"])
    stage = st.sidebar.selectbox("Growth stage", ["vegetative", "flowering", "harvest"])

    # Image upload
    img = st.sidebar.file_uploader("Leaf photo (JPG/PNG)", type=["jpg", "jpeg", "png"])

    # Offline banner
    if s.offline_mode:
        st.sidebar.info("Offline mode enabled — showing cached weather (if available).")

    return {
        "region": selected_region,
        "lat": lat,
        "lon": lon,
        "timezone": tz,
        "crop": crop,
        "season": season,
        "stage": stage,
        "image_file": img,
    }


def _display_topk(top2: List[Tuple[str, float]]) -> None:
    cols = st.columns(len(top2))
    for i, (lab, p) in enumerate(top2):
        with cols[i]:
            st.markdown(f"**{lab}**")
            st.write(f"{p:.3f}")


def panel_diagnosis(image_file) -> Dict:
    """
    Run ONNX inference if model exists; otherwise show a clear card.
    Returns a dict used by downstream panels.
    """
    st.subheader("Analysis")
    out = {"label": None, "confidence": None, "top2": [], "uncertain": True, "warnings": [], "thumb": None}

    # Model presence + warnings
    warnings = _sanity_warnings()
    for w in warnings:
        st.info(w)
    try:
        model = _get_model()
    except Exception as e:
        st.error("Model not found or failed to load. Add models/cnn.onnx & models/normalization.json.")
        st.caption(str(e))
        return out

    if not image_file:
        st.write("Upload a leaf photo to run diagnosis.")
        return out

    # Display thumbnail
    raw = image_file.read()
    thumb = BytesIO(raw)
    st.image(thumb, caption="Uploaded Leaf", width=220)
    out["thumb"] = thumb

    # Predict
    try:
        pred = v_infer.predict(raw)
        label = pred.get("label")
        conf = float(pred.get("confidence") or 0.0)
        top2 = [(a, float(b)) for a, b in (pred.get("top2") or [])]
        
        # Only show the initial ONNX prediction if we are NOT going to override it immediately
        # or if we want to show it as "Preliminary Analysis".
        # For now, we will keep it but make the label generic.
        st.markdown(f"**Preliminary Analysis:** {label}")
        # We hide confidence here to avoid confusion if it changes later, or show it.
        # Let's show it but keep it subtle.
        st.caption(f"Confidence: {conf:.3f}")
        
        # _display_topk(top2) # Optional: hide top-k if we want a cleaner UI
        out.update({"label": label, "confidence": conf, "top2": top2, "uncertain": conf < (get_settings().confidence_threshold or 0.55)})
    except Exception as e:
        st.error("Failed to run inference.")
        st.caption(str(e))
    return out


def panel_outlook(region_info: Dict, crop: str, disease: str, *, days: int = 7) -> Dict:
    """
    Weather outlook + disease-weather risk, offline-first.
    """
    st.subheader("7-Day Outlook & Risk")
    lat, lon = float(region_info["lat"]), float(region_info["lon"])

    state, fc = get_weather(lat, lon, days)
    if state in {"stale_cache", "missing"}:
        st.warning("Weather from cache (stale) or unavailable — values may be outdated.")

    if not fc:
        st.error("Outlook unavailable (no weather data).")
        return {"state": state, "risk_score": 0.0, "risk_badge": "green", "daily": []}

    # Compute risk from thresholds
    try:
        bands = get_bands(crop, disease)
        risk_obj = disease_weather_risk(fc, bands, horizon_days=days)
        risk, badge = float(risk_obj["score"]), str(risk_obj["badge"])
    except Exception as e:
        st.error("Failed to compute disease-weather risk.")
        st.caption(str(e))
        return {"state": state, "risk_score": 0.0, "risk_badge": "green", "daily": []}

    # Render summary header
    color = TOKENS.get(badge, TOKENS["muted"])
    st.markdown(
        f"**Source:** `{state}`  •  **Risk:** <span style='color:{color}'>{badge.upper()}</span>  •  **Score:** {risk:.3f}",
        unsafe_allow_html=True,
    )

    # Render a compact table for first few days (with fallback)
    daily = risk_obj.get("daily", [])[:days]
    cols = ["date", "temp_mean_c", "rh_mean_pct", "rain_hours", "score"]
    _render_table(daily, cols)

    return {"state": state, "risk_score": risk, "risk_badge": badge, "daily": daily}


def panel_advice(label: Optional[str], confidence: Optional[float], region: str,
                 season: str, stage: str, scores: Dict) -> Dict:
    """
    Dynamic advice via Groq if a confident label is present; else fallback.
    """
    st.subheader("Advice")
    s = get_settings()
    threshold = float(s.confidence_threshold or 0.55)

    if not label or confidence is None or confidence < threshold:
        out = fallback_uncertain()
        st.info("Diagnosis uncertain — showing neutral, chemical-free guidance.")
    else:
        # label like "tomato|early_blight"
        try:
            out = compose_dynamic_advice(
                label=label, region=region, season=season, stage=stage,
                pws=float(scores.get("planting_window_score", 0.0) or 0.0),
                risk=float(scores.get("disease_weather_risk", 0.0) or 0.0),
                badge=str(scores.get("risk_badge", "green") or "green"),
            )
        except Exception as e:
            st.error("Dynamic advice service failed; showing fallback.")
            st.caption(str(e))
            out = fallback_uncertain()

    # Render result
    if out.get("blocked"):
        st.error("Advice blocked by safety checks:")
        for e in out.get("errors", []):
            st.write(f"- {e}")
    steps = out.get("steps") or []
    if steps:
        for i, sline in enumerate(steps, 1):
            st.markdown(f"{i}. {sline}")
    if out.get("safety_note"):
        st.caption("**Safety:** " + out["safety_note"])
    if out.get("phi_wh"):
        st.caption(out["phi_wh"])
    if out.get("source_url"):
        st.caption(f"[Source link]({out['source_url']})")

    return out


def panel_history(save_payload: Optional[Dict]) -> None:
    """
    Save-to-history button + recent entries + export CSV button.
    """
    st.subheader("History")
    cols = st.columns([1, 1, 2])

    # Save current event
    with cols[0]:
        if st.button("💾 Save to history", use_container_width=True, disabled=not bool(save_payload)):
            try:
                ts = record_event(save_payload)
                st.success(f"Saved at {ts}")
            except Exception as e:
                st.error("Failed to save history.")
                st.caption(str(e))

    # Export
    with cols[1]:
        if st.button("⬇️ Export CSV", use_container_width=True):
            try:
                out_path = get_settings().paths.artifacts_dir / "history_export.csv"
                n = export_csv(out_path)
                st.success(f"Exported {n} rows → {out_path}")
            except Exception as e:
                st.error("Export failed.")
                st.caption(str(e))

    # Recent table (with pandas→markdown fallback)
    try:
        rows = list_history(limit=20)
    except Exception as e:
        st.error("Failed to read history.")
        st.caption(str(e))
        return

    if not rows:
        st.info("No history yet. Save a run to see it here.")
        return

    cols = [
        "timestamp", "region", "crop", "season",
        "diagnosis_label", "confidence", "planting_window_score",
        "disease_weather_risk", "advice_hash", "user_notes",
    ]
    _render_table(rows, cols)


# ---- helper to compute Planting Window Score from calendar ---- #

def compute_scores_for(region: str, crop: str, season: str, date_iso: str,
                       risk_score: float, risk_badge: str) -> Dict:
    """
    Convenience: compute Planting Window Score using calendars.csv,
    bundle both scores for advice panel input.
    """
    try:
        pws = float(planting_window_score_for(region, crop, season, date_iso))
    except Exception:
        pws = 0.0
    return {
        "planting_window_score": pws,
        "disease_weather_risk": float(risk_score),
        "risk_badge": str(risk_badge),
    }
