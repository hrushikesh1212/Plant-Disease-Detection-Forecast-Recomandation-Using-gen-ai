# Agri-Assist 🌾

> A CPU-first, offline-capable crop disease advisory app for smallholder farmers in India (Telangana & Andhra Pradesh).

Upload a photo of a diseased crop leaf → get a diagnosis, weather-based risk score, and safe agronomic advice — all in one page.

---

## What Is This Project?

Smallholder farmers often lack access to agronomists. Agri-Assist bridges that gap by combining:
- A **local AI model** that diagnoses crop leaf diseases from a photo (no GPU needed)
- A **cloud AI validator** (Google Gemini) that cross-checks the diagnosis
- **Live weather data** to assess how likely the disease will spread
- A **large language model** (LLaMA-4 via Groq) that generates safe, culturally appropriate treatment advice
- A **guardrail system** that prevents dangerous or incorrect chemical recommendations

Supported crops: **Tomato, Potato, Rice**
Supported diseases: Early Blight, Late Blight (tomato/potato), Blast, Sheath Blight (rice)

---

## What We Built

| Component | What We Did |
|---|---|
| **Dataset** | Downloaded & balanced Kaggle datasets (650 images/class × 6 classes) |
| **Model** | Fine-tuned ConvNeXt-Tiny on PyTorch → exported to ONNX (106 MB, CPU-only) |
| **Gemini Validator** | Added Google Gemini 2.5 Flash as a second-opinion plant pathologist |
| **Weather Engine** | Offline-first pipeline using Open-Meteo API with 12-hour disk caching |
| **Risk Scorer** | Computes 7-day disease-weather risk using threshold bands per disease |
| **Planting Window** | Triangular scoring function from regional crop calendars |
| **LLM Advice** | Groq-hosted LLaMA-4 generates structured JSON advice with dose/PHI/WH |
| **Safety Guardrails** | Blocks advice if dose range, PHI, or source URL are missing/invalid |
| **Persistence** | SQLite history + CSV export for all diagnosed events |
| **UI** | Single-page Streamlit app wired end-to-end |

---

## Project Structure

```
agri-assist/
├── app_streamlit.py          # Main entry point
├── config/                   # YAML configs (thresholds, disease bands, paths)
├── data/                     # Labels, calendars, KB advice, regions, weather samples
├── models/                   # ONNX model + normalization JSON
├── modules/
│   ├── core/                 # Config loader, IO validators, cache, logging
│   ├── vision/               # ONNX inference + Gemini client + label utils
│   ├── weather/              # Open-Meteo client with offline caching
│   ├── features/             # Risk scorer + planting window scorer
│   ├── advice/               # Groq LLM client + KB composer + guardrails
│   ├── persistence/          # SQLite store
│   └── ui/                   # All Streamlit panel components
├── scripts/                  # Dataset download + model training + test scripts
└── artifacts/                # DB, logs, cache, CSV exports, training logs
```

---

## End-to-End Flow

```
USER INPUT (Streamlit Sidebar)
  Region → lat/lon
  Crop (tomato / potato / rice)
  Season (kharif / rabi / summer)
  Growth Stage (vegetative / flowering / harvest)
  Upload leaf image (JPG/PNG)
        │
        ▼
┌─────────────────────────────┐
│  STEP 1: Local ONNX Model   │
│  ConvNeXt-Tiny (CPU, 106MB) │
│  Image → resize 224×224     │
│  → ImageNet normalize       │
│  → ONNX inference           │
│  → softmax over 6 classes   │
│  Output: label + confidence │
└────────────┬────────────────┘
             │  confidence ≥ 0.50?
             ▼
┌─────────────────────────────┐
│  STEP 2: Gemini 2.5 Flash   │  ← Cloud API (Google)
│  Second-opinion validator   │
│  Sends raw image + ONNX     │
│  prediction as prompt       │
│  Returns: label, confidence,│
│  reasoning, match (bool)    │
│  → OVERRIDES ONNX result    │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  STEP 3: Weather Fetch      │
│  Open-Meteo API (free)      │
│  Priority: fresh cache →    │
│  stale cache → live fetch   │
│  → offline-first (12h TTL)  │
│  Output: 7-day forecast     │
│  (tmax, tmin, RH, precip)   │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  STEP 4: Disease Risk Score │
│  Load threshold bands from  │
│  thresholds.csv + YAML      │
│  For each of 7 days:        │
│  score = 0.4×temp_match     │
│        + 0.4×RH_match       │
│        + 0.2×rain_match     │
│  Mean → badge:              │
│  🟢 Low / 🟡 Amber / 🔴 High │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  STEP 5: Planting Window    │
│  Load calendars.csv         │
│  Triangular decay score     │
│  centered on sow midpoint   │
│  Output: 0.0 – 1.0 score   │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  STEP 6: LLM Advice (Groq)  │  ← Cloud API (Groq)
│  Model: LLaMA-4 Scout 17B   │
│  Input JSON: crop, disease, │
│  region, season, stage,     │
│  risk badge, planting score,│
│  chemical safe-ranges (KB)  │
│                             │
│  confidence < 0.50?         │
│  → fallback_uncertain()     │
│    (4 generic cultural tips,│
│     no chemicals)           │
│                             │
│  confidence ≥ 0.50?         │
│  → Groq LLM generates:      │
│    steps[], chemical dose,  │
│    PHI, WH, safety note     │
│                             │
│  → GUARDRAILS CHECK:        │
│    dose_min ≤ dose ≤ max?   │
│    PHI + WH present?        │
│    source URL present?      │
│    If any fail → BLOCKED    │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  STEP 7: Output + History   │
│  Render advice steps in UI  │
│  Save to SQLite (app.db)    │
│  Export as CSV on request   │
└─────────────────────────────┘
```

---

## Key Processing Details

### Image Preprocessing
Raw upload → PIL open as RGB → resize to **224×224** (bilinear) → divide by 255 → subtract ImageNet mean `[0.485, 0.456, 0.406]` → divide by std `[0.229, 0.224, 0.225]` → reshape to `[1, 3, 224, 224]` (NCHW).

### Dual-AI Validation
ONNX runs fast and locally. Gemini 2.5 Flash runs as an independent plant pathologist and **overrides** the ONNX result. If Gemini fails or is skipped, ONNX is the fallback. This two-stage approach reduces single-model errors.

### Offline-First Design
Weather data is cached to disk for 12 hours. If the API is unreachable, stale cache is served. The ONNX model runs fully locally — only Gemini and Groq require internet.

### Chemical Safety Guardrails
Before any pesticide/fungicide advice is shown:
1. Dose must be within the validated `[dose_min, dose_max]` range from the knowledge base
2. Pre-Harvest Interval (PHI) and Withholding Period (WH) must both be present
3. A source URL must be cited

If any check fails → advice is **blocked**, and only cultural/non-chemical steps are shown.

### Model Training (Offline, One-Time)
1. `scripts/fetch_kaggle.py` — downloads & maps Kaggle images to 6 disease classes
2. `scripts/train_to_onnx_pro.py` — fine-tunes ConvNeXt-Tiny with warmup (head only) → full fine-tune with AMP + early stopping → exports to `models/cnn.onnx`
- Best result: **val accuracy 66.4%** at epoch 15 (balanced 650 images/class)

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Local inference | ONNX Runtime (CPU), ConvNeXt-Tiny |
| Vision validation | Google Gemini 2.5 Flash |
| LLM advice | Meta LLaMA-4 Scout 17B via Groq API |
| Weather | Open-Meteo (free, no API key) |
| Storage | SQLite (local), disk JSON cache |
| Training | PyTorch + torchvision (offline, GPU) |
| Config | YAML + python-dotenv |

---

## Quick Start

```bash
# 1. Install dependencies
pip install streamlit onnxruntime pillow numpy pyyaml python-dotenv google-generativeai requests

# 2. Set API keys
echo "GEMINI_API_KEY=your_key_here" > .env
# (optional) export GROQ_API_KEY=your_key_here

# 3. Run the app
streamlit run app_streamlit.py
```

> The ONNX model (`models/cnn.onnx`) must be present. See `scripts/train_to_onnx_pro.py` to retrain, or download a pre-trained checkpoint.

---

## APIs Used

| API | Purpose | Key Required |
|---|---|---|
| Open-Meteo | 7-day weather forecast | No |
| Google Gemini | Leaf disease image validation | Yes (`GEMINI_API_KEY`) |
| Groq | LLaMA-4 agronomic advice generation | Yes (`GROQ_API_KEY`) |
