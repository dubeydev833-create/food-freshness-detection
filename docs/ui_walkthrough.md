# 🥗 FreshCheck AI — SaaS UI/UX Documentation & Screen Walkthrough

This document showcases the commercial SaaS interface architecture, visual design system, dark and light theme engine, user authentication workflows, and screen layouts for **FreshCheck AI**.

---

## 🎨 Visual Identity & Design System

FreshCheck AI is engineered to look and feel like a modern, enterprise-grade AI analytics platform:

- **Primary Brand Accent**: `#10B981` (Emerald Green)
- **AI Accent**: `#6366F1` (Indigo Gradient to `#38BDF8`)
- **Fresh Tier**: `#10B981` (Emerald Green)
- **Moderate Tier**: `#F59E0B` (Warning Amber)
- **Spoiled Tier**: `#EF4444` (Critical Red)

### Theme Engine Support:
- **Dark Mode (Default)**:
  - Deep Canvas: `#0B1220`
  - Elevated Surfaces & Cards: `#111827`
  - Subtle Borders & Dividers: `#1F2937`
  - High-Contrast Typography: `#F8FAFC` & `#E2E8F0`
- **Light Mode**:
  - Crisp Canvas: `#F8FAFC`
  - Surface Cards: `#FFFFFF`
  - Subtle Borders: `#E2E8F0`
  - High-Contrast Typography: `#0F172A` & `#334155`

---

## 🖥️ Screen Walkthrough

### 1. Home Dashboard (`frontend/views/dashboard.py`)

#### Dark Mode:
![Dashboard Dark Mode](screenshots/dashboard_dark.png)

#### Light Mode:
![Dashboard Light Mode](screenshots/dashboard_light.png)

- **Personalized Header**: Dynamic greeting tailored to the authenticated user.
- **Top SaaS Navigation Bar**: Brand logo, navigation tabs (`Home`, `Analyzer`, `Analytics`), one-click Dark/Light mode theme toggle (`☀️ Light` / `🌙 Dark`), and User Profile / Sign In button.
- **Inventory Metrics Cards**: Real-time KPI cards for Total Scans, Fresh Items, Moderate Items, and Spoiled Items computed from live backend history.
- **Category Explorer**: 2 prominent inspection cards for **Fruits** (Apple, Banana, Mango, Orange, etc.) and **Vegetables** (Tomato, Potato, Onion, Cucumber, etc.).
- **3-Step "How It Works" Guide**: High-level visual explanation of Image Capture $\to$ Neural Inference $\to$ Cold Chain Guidance.
- **Food Quality Standards Accordion**: Storage best practices and cold chain safety guidelines.
- **Live Activity Feed**: Interactive table displaying recent food evaluations.

---

### 2. User Authentication Experience (`frontend/views/auth.py`)
![Sign In & Sign Up](screenshots/auth_signin.png)

- **Segmented Switcher**: Seamless toggle between Sign In and Sign Up tabs without page reloads.
- **Real-Time Client-Side Validation**:
  - Email format verification (`user@example.com`).
  - Password complexity: Minimum 8 characters, requiring at least one letter and one number.
  - Confirmation password match verification.
- **Password Visibility Toggle**: Show/hide password option for enhanced user convenience.
- **JWT Session State Management**: Stores bearer token and user profile in Streamlit session state upon successful authentication.
- **Backend Auth Endpoints**: Integrates with `POST /auth/login`, `POST /auth/signup`, `GET /auth/me`, and `POST /auth/logout`.

---

### 3. Food Freshness Analyzer (`frontend/views/analyzer.py`)
![Food Analyzer](screenshots/analyzer_dark.png)

- **Multi-Modal Image Input**: Dual support for drag-and-drop photo upload (`.jpg`, `.jpeg`, `.png`, `.webp`) and live camera frame capture.
- **Produce Category Selection**: Strict alignment with supported classes (`Fruits`, `Vegetables`) with client-side rejection of unsupported categories.
- **Environmental Telemetry**:
  - Storage temperature in Celsius (`-30.0°C` to `55.0°C`).
  - Storage condition (`Refrigerated`, `Room Temperature`, `Frozen`, `Cool & Dry`, `Pantry`).
  - Storage duration (Value with Days/Hours selector).
- **Duplicate Submission Protection**: Prevents duplicate requests during inference.
- **User Attribution**: Automatically attaches the user's bearer authentication token to the analysis request.

---

### 4. Neural Prediction Results (`frontend/views/results.py`)
![Results View](screenshots/results_dark.png)

- **Freshness Tier Banner**: Color-coded banner displaying predicted tier (`Fresh`, `Moderate`, or `Spoiled`).
- **Theme-Adapted Visualizations**:
  - Horizontal probability distribution chart across all 3 classes.
  - Semi-circular confidence gauge meter.
- **Categorical Storage Recommendations**: Actionable storage guidelines and temperature alerts (e.g. Danger Zone warnings).
- **Food Safety Disclaimer**: Mandatory notice stating that optical AI analysis cannot confirm bacterial or food safety.

---

### 5. Historical Scan Analytics (`frontend/views/history.py`)
![Scan Analytics](screenshots/history_dark.png)

- **Theme-Aware Plotly Charts**:
  - Category breakdown donut/bar chart.
  - Freshness tier distribution donut chart.
  - Chronological scan activity scatter plot.
- **Search & Multi-Facet Filtering**: Filter records by category, freshness tier, and text search (ID, storage condition).
- **Database Management**: Confirmation dialog to permanently clear scan records.

---

## 🔄 User Journey & Authentication Flow

```mermaid
flowchart TD
    A["User Arrives at FreshCheck AI"] --> B{"Authenticated?"}
    B -- No --> C["Click 'Sign In' or Proceed as Guest"]
    C --> D["Sign In / Sign Up Modal"]
    D --> E["Validate Credentials & Receive JWT"]
    E --> F["Store Session: Bearer Token & User Profile"]
    B -- Yes --> G["Personalized Dashboard"]
    F --> G
    G --> H["Select Food Analyzer"]
    H --> I["Upload Image & Optional Telemetry"]
    I --> J["Submit to POST /predict with Auth Bearer"]
    J --> K["Display Theme-Adapted Results & Guidelines"]
    K --> L["View Historical Trends & Database Logs"]
```
