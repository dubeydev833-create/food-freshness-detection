# 🥗 FreshCheck AI — Web Frontend Application

A modern, responsive, and intuitive web platform for **FreshCheck AI**, built with **Streamlit**, **Plotly**, **Pillow**, and **Requests**.

---

## 🎨 Visual Design System & Palette

FreshCheck AI follows a clean, professional palette designed for a polished user experience:
- **Primary Emerald Green** (`#10B981` / `#059669` / `#ECFDF5`): Freshness, vitality, and safe produce.
- **Moderate Warning Amber** (`#F59E0B` / `#FFFBEB`): Items nearing expiration or requiring prompt preparation.
- **Spoiled Critical Red** (`#EF4444` / `#FEF2F2`): Items with visible spoilage or decay.
- **Neutral Canvas** (`#F8FAFC` background, `#FFFFFF` cards, `#0F172A` headlines, `#E2E8F0` borders).
- **Typography & Components**: Plus Jakarta Sans, rounded cards (`14px`), subtle drop shadows, interactive Plotly visualizations, live connectivity badges, and actionable storage advice.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.9+ (Tested on Python 3.10 – 3.14)
- Virtual environment recommended

### 2. Install Dependencies
```bash
pip install -r frontend/requirements.txt
```

### 3. Launch Frontend Application
```bash
streamlit run frontend/app.py
```
The application will automatically open in your browser at `http://localhost:8501`.

### 4. Backend Configuration
By default, FreshCheck AI connects to the backend at `http://localhost:8000`.

To specify a custom backend location in production or deployment environments:
```bash
# On Linux / macOS:
export BACKEND_URL="http://your-backend-host:8000"

# On Windows PowerShell:
$env:BACKEND_URL = "http://your-backend-host:8000"
```
You may also configure `BACKEND_URL` in `.streamlit/secrets.toml`.

---

## 📁 Frontend Directory Architecture

```
frontend/
├── .streamlit/
│   └── config.toml           # Theme styling (emerald primary, font, upload limits)
├── assets/
│   └── style.css             # High-end CSS (cards, hero banner, badges, status pills)
├── components/
│   ├── __init__.py
│   ├── navbar.py             # Top hero banner and discreet service status indicator
│   ├── metrics_cards.py      # Summary KPI cards (Total, Fresh, Moderate, Spoiled)
│   ├── charts.py             # Plotly gauges, horizontal probability bars, donuts, timeline
│   ├── recommendations.py    # Science-backed food storage actions per category & status
│   └── modals.py             # Empty states, disclaimer alerts, offline guides
├── views/
│   ├── __init__.py
│   ├── dashboard.py          # Home Dashboard with real stats and recent scans
│   ├── analyzer.py           # Food Analyzer with drag-and-drop & camera input
│   ├── results.py            # Results display with probability graphs & disclaimer
│   └── history.py            # Scan History & Analytics with interactive filters
├── api_client.py             # HTTP client for FastAPI backend integration
├── config.py                 # Application configuration, constants, and endpoints
├── requirements.txt          # Frontend dependencies
├── app.py                    # Main Streamlit application
└── README.md                 # Frontend documentation
```

---

## 🔌 API Endpoints Integration

The frontend communicates with the FastAPI backend via standard REST endpoints:

### 1. Health Probe
- **Endpoint**: `GET /health`
- **Response**: `{"status": "healthy"}`

### 2. Neural Freshness Prediction
- **Endpoint**: `POST /predict`
- **Request Type**: `multipart/form-data`
  - `file`: Raw image bytes (`.jpg`, `.png`, `.webp`)
  - `category`: `"Fruits"` | `"Vegetables"` (Meat & Dairy removed to focus model accuracy on produce)
  - `temperature_celsius`: Optional float (e.g., `4.0`)
  - `storage_condition`: Optional string (`"Refrigerated"`, `"Room Temperature"`, etc.)
  - `storage_duration_days`: Optional float
- **Response**:
```json
{
  "predicted_class": "Fresh",
  "confidence": 0.9412,
  "probabilities": {
    "Fresh": 0.9412,
    "Moderate": 0.0450,
    "Spoiled": 0.0138
  },
  "category": "Fruits",
  "metadata": {
    "category": "Fruits",
    "temperature_celsius": 4.0,
    "storage_condition": "Refrigerated",
    "storage_duration_days": 2.0,
    "metadata_supplied": true
  }
}
```

### 3. Historical Scans
- **Endpoint**: `GET /history`
- **Response**: List of previous scan records with timestamps, categories, predicted classes, and confidence scores.

### 4. Clear History
- **Endpoint**: `DELETE /history` (or `POST /history/clear`)
- **Response**: `{"status": "success", "deleted_count": 12}`

---

## 🛡️ Food Safety Notice

FreshCheck AI implements an explicit safety disclaimer across the application:
> **Important Food Safety Disclaimer**: Predictions are generated strictly by image-based computer vision analysis and cannot confirm bacterial food safety, internal pathogens (such as *Salmonella*, *Listeria*, or *E. coli*), or chemical toxins. Confidence scores measure visual classification certainty, not a food safety guarantee. Always inspect smell, texture, storage history, and packaging integrity before consuming food.
