# FreshCheck AI — Smart Food Freshness Detection System

FreshCheck AI is a four-member college mini-project that leverages deep learning and computer vision to evaluate the freshness of food items (Fruits, Vegetables, Meat, and Dairy) into three distinct quality levels: **Fresh**, **Moderate**, and **Spoiled**.

---

## 👥 Team Responsibilities
- **Member 1 (Machine Learning & Modeling)**: Deep learning model architecture, transfer learning with MobileNetV2/CNNs, model weights training, and evaluation (`.keras`).
- **Member 2 (Computer Vision & Preprocessing)**: Image format validation, resizing, normalization pipeline, visual feature extraction, and metadata verification (`image_processing/`).
- **Member 3 (Backend API & Database)**: FastAPI REST service, database storage for historical scans, model inference orchestration (`POST /predict`, `GET /history`).
- **Member 4 (Frontend & UI/UX)**: Modern Streamlit dashboard, visual design system, Food Analyzer, interactive Plotly visualizations, recommendations engine, and backend integration (`frontend/`).

---

## 🖥️ Running the Frontend Application (Member 4)

### 1. Installation
Ensure Python 3.9+ is installed, then install dependencies:
```bash
pip install -r frontend/requirements.txt
```

### 2. Launch Streamlit Web UI
```bash
streamlit run frontend/app.py
```
Open `http://localhost:8501` in your browser.

### 3. Backend Integration
The frontend connects to the backend at `http://localhost:8000` (or the URL configured via `BACKEND_URL`).

To run the full stack:
```bash
# Terminal 1 — FastAPI Backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Streamlit Frontend
streamlit run frontend/app.py
```

---

## 🔬 Freshness Classification Classes
1. 🟢 **Fresh**: Food shows optimal visual characteristics and firmness.
2. 🟡 **Moderate**: Early signs of aging, oxidation, or moisture loss; consume promptly.
3. 🔴 **Spoiled**: Visible decay, discoloration, mold, or spoilage; do not consume.

---

## ⚠️ Food Safety Disclaimer
FreshCheck AI provides computer-vision-based visual classification. An optical prediction **cannot confirm microbiological food safety or internal bacterial toxins**. Confidence scores reflect model pattern certainty, not food safety probability. Always inspect smell, texture, and expiration dates before consuming.
