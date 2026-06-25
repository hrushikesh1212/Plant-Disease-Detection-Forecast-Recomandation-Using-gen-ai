# app_streamlit.py
"""
Agri-Assist — Single-page Streamlit app (CPU-only, offline-first)

Wires the real modules:
- Inputs (region/crop/season/stage/image)
- Vision ONNX → diagnosis (or “uncertain” fallback)
- Weather client (cache/live) → Disease–Weather Risk
- Calendars → Planting Window Score
- Groq LLM → dynamic advice (guardrails enforced)
- Persistence → save history & export

Run:
  streamlit run app_streamlit.py

Checklist (this file)
- [ ] No hardcoded advice; Groq path used when confident diagnosis
- [ ] Offline banner shown if offline_mode true
- [ ] Weather source badge (live/fresh_cache/stale_cache/missing)
- [ ] History save writes all required fields; export works
"""

from __future__ import annotations

import hashlib
from datetime import date
from typing import Dict, Optional

import streamlit as st

from modules.ui.components import (
    sidebar_inputs,
    panel_diagnosis,
    panel_outlook,
    panel_advice,
    panel_history,
    compute_scores_for,
)
from modules.vision.labels import split_label
from modules.core.config import get_settings
from modules.vision.gemini_client import validate_prediction


# ---------- helpers ----------

def _advice_hash_from_output(out: Dict) -> str:
    """Derive a stable short hash from rendered advice (for persistence)."""
    steps = "\n".join(out.get("steps") or [])
    note = out.get("safety_note") or ""
    h = hashlib.sha256((steps + "\n" + note).encode("utf-8")).hexdigest()
    return h[:12]


# ---------- page setup ----------

st.set_page_config(page_title="Agri-Assist (Demo)", layout="wide")
st.title("🌾 Agri-Assist — Crop Guidance (Demo)")
st.caption("CPU-only inference • Offline-first weather • Safety guardrails before advice")

s = get_settings()
if s.offline_mode:
    st.info("Offline mode is ON — the app will use cached weather if live fetch fails.")

# ---------- sidebar inputs ----------

inputs = sidebar_inputs()
region = inputs["region"]
lat, lon = inputs["lat"], inputs["lon"]
crop = inputs["crop"]
season = inputs["season"]
stage = inputs["stage"]
image_file = inputs["image_file"]

# ---------- panel: diagnosis ----------

diag = panel_diagnosis(image_file)

# ---------- panel: outlook & risk (only when we know disease) ----------

outlook = {"state": "missing", "risk_score": 0.0, "risk_badge": "green", "daily": []}
scores = {"planting_window_score": 0.0, "disease_weather_risk": 0.0, "risk_badge": "green"}
label_for_advice: Optional[str] = None
confidence_for_advice: Optional[float] = None

if diag["label"] and not diag["uncertain"]:
    try:
        crop_detected, disease_detected = split_label(diag["label"])
        with st.container():
            outlook = panel_outlook(
                {"lat": lat, "lon": lon, "region": region, "timezone": inputs.get("timezone", "Asia/Kolkata")},
                crop_detected,
                disease_detected,
                days=7,
            )
        # compute combined scores (PWS + risk) for advice
        today_iso = date.today().isoformat()
        scores = compute_scores_for(
            region=region,
            crop=crop_detected,
            season=season,
            date_iso=today_iso,
            risk_score=outlook["risk_score"],
            risk_badge=outlook["risk_badge"],
        )
        label_for_advice = diag["label"]
        confidence_for_advice = diag["confidence"]

        # --- GEMINI VALIDATION (OVERRIDE) ---
        # Ensure we always attempt validation if we have an image, regardless of ONNX confidence,
        # OR ensure that if ONNX was confident enough to enter here, we definitely try.
        if image_file is not None:
            try:
                # 1. Reset pointer to read bytes safely
                # IMPORTANT: Streamlit's UploadedFile object behaves like a file.
                # If it was read once in panel_diagnosis, the pointer is at the end.
                # We MUST seek(0) to read it again.
                image_file.seek(0)
                img_bytes = image_file.read()
                
                # Debug: check if we actually got bytes
                # st.write(f"Debug: Image bytes read: {len(img_bytes)}")

                # 2. Call Gemini
                with st.spinner("Analyzing image..."):
                    val_res = validate_prediction(img_bytes, diag["label"])

                # 3. Override standard diagnosis variables if Gemini succeeded
                if not val_res.get("skipped"):
                    # Use Gemini's label as the GROUND TRUTH for the rest of the app
                    label_for_advice = val_res["label"]
                    confidence_for_advice = val_res["confidence"]
                    reasoning_text = val_res.get("reasoning", "")
                    
                    # Update the outlook/scores based on the NEW label
                    if label_for_advice:
                        crop_detected, disease_detected = split_label(label_for_advice)
                    else:
                        crop_detected, disease_detected = "unknown", "unknown"
                    
                    # Re-compute Outlook with Gemini's disease
                    outlook = panel_outlook(
                        {"lat": lat, "lon": lon, "region": region, "timezone": inputs.get("timezone", "Asia/Kolkata")},
                        crop_detected,
                        disease_detected,
                        days=7,
                    )
                    
                    # Re-compute Scores
                    scores = compute_scores_for(
                        region=region,
                        crop=crop_detected,
                        season=season,
                        date_iso=today_iso,
                        risk_score=outlook["risk_score"],
                        risk_badge=outlook["risk_badge"],
                    )

                    # 4. Display Final Diagnosis with Reasoning (Generic Header)
                    st.divider()
                    st.subheader("Classification")
                    st.markdown(f"**Result:** {label_for_advice}  \n**Confidence:** {confidence_for_advice:.2f}")
                    if reasoning_text:
                        st.info(f"**Reasoning:** {reasoning_text}")

            except Exception as e_val:
                # If Gemini fails, we silently fall back to ONNX (already set in variables)
                st.error(f"Validation error: {e_val}") # Changed to error to see if it's failing

    except Exception as e:
        st.error("Failed to compute weather risk for the detected disease.")
        st.caption(str(e))
else:
    st.subheader("7-Day Outlook & Risk")
    st.info("Upload a photo and obtain a confident diagnosis to compute disease-specific risk.")

# ---------- panel: advice (Groq or fallback) ----------

adv = panel_advice(
    label=label_for_advice,
    confidence=confidence_for_advice,
    region=region,
    season=season,
    stage=stage,
    scores=scores,
)

# ---------- panel: history (assemble payload and render) ----------

save_payload: Optional[Dict] = None
if diag["label"]:
    try:
        ah = adv.get("meta", {}).get("advice_hash") or _advice_hash_from_output(adv)
        save_payload = {
            "region": region,
            "crop": crop if not diag["label"] else split_label(diag["label"])[0],
            "season": season,
            "diagnosis_label": diag["label"] or "",
            "confidence": float(diag["confidence"] or 0.0),
            "top2": diag.get("top2") or [],
            "planting_window_score": float(scores.get("planting_window_score", 0.0) or 0.0),
            "disease_weather_risk": float(scores.get("disease_weather_risk", 0.0) or 0.0),
            "advice_hash": ah,
            "user_notes": "",
        }
    except Exception:
        save_payload = None  # be safe; UI will disable save if payload missing

panel_history(save_payload)
