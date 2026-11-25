"""Generate visual preview mockup images for FreshCheck AI UI documentation.

Generates high-resolution screenshots for:
- Dashboard (Dark & Light modes)
- Analyzer (Dark mode)
- Results (Dark mode)
- History & Analytics (Dark mode)
- User Authentication (Sign In & Sign Up)
"""

import os
from PIL import Image, ImageDraw


def create_mockup(
    filename: str,
    title: str,
    subtitle: str,
    content_type: str,
    theme: str = "dark",
):
    os.makedirs("docs/screenshots", exist_ok=True)
    width, height = 1200, 750

    is_dark = theme == "dark"
    bg_canvas = "#0B1220" if is_dark else "#F8FAFC"
    bg_card = "#111827" if is_dark else "#FFFFFF"
    bg_subtle = "#1E293B" if is_dark else "#F1F5F9"
    border_color = "#1F2937" if is_dark else "#E2E8F0"
    text_primary = "#F8FAFC" if is_dark else "#0F172A"
    text_muted = "#94A3B8" if is_dark else "#64748B"
    text_body = "#E2E8F0" if is_dark else "#334155"

    img = Image.new("RGB", (width, height), color=bg_canvas)
    draw = ImageDraw.Draw(img)

    # Top Navbar Simulation
    draw.rectangle([0, 0, width, 60], fill=bg_card, outline=border_color, width=1)
    # Brand
    draw.text((30, 20), "🥗 FreshCheck AI", fill="#10B981")
    # Links
    draw.text((250, 22), "🏠 Home", fill="#10B981" if content_type == "dashboard" else text_muted)
    draw.text((350, 22), "🔬 Analyzer", fill="#10B981" if content_type == "analyzer" else text_muted)
    draw.text((470, 22), "📊 Analytics", fill="#10B981" if content_type == "history" else text_muted)
    # Theme toggle & Auth
    draw.rounded_rectangle([width - 240, 14, width - 150, 46], radius=6, fill=bg_subtle, outline=border_color, width=1)
    draw.text((width - 225, 22), "☀️ Light" if is_dark else "🌙 Dark", fill=text_primary)

    draw.rounded_rectangle([width - 135, 14, width - 30, 46], radius=6, fill="#10B981")
    draw.text((width - 118, 22), "👤 Account" if content_type != "auth" else "🔑 Sign In", fill="#FFFFFF")

    # Main Hero Banner (Emerald gradient)
    draw.rounded_rectangle([30, 80, width - 30, 180], radius=14, fill="#065F46")
    draw.text((60, 100), f"🥗 FreshCheck AI — {title}", fill="#FFFFFF")
    draw.text((60, 135), subtitle, fill="#D1FAE5")
    draw.text((width - 240, 120), "🟢 Service Operational", fill="#FFFFFF")

    if content_type == "dashboard":
        # 4 KPI Metric Cards
        cards = [
            ("TOTAL SCANS", "48", "Lifetime evaluated", "#3B82F6"),
            ("FRESH ITEMS", "32 (66.7%)", "Safe to consume", "#10B981"),
            ("MODERATE ITEMS", "11 (22.9%)", "Inspect & use soon", "#F59E0B"),
            ("SPOILED ITEMS", "5 (10.4%)", "Critical / discard", "#EF4444"),
        ]
        card_w = (width - 60 - 3 * 20) // 4
        for i, (ctitle, cval, csub, color) in enumerate(cards):
            x0 = 30 + i * (card_w + 20)
            x1 = x0 + card_w
            draw.rounded_rectangle([x0, 205, x1, 310], radius=12, fill=bg_card, outline=border_color, width=2)
            draw.line([(x0, 205), (x1, 205)], fill=color, width=5)
            draw.text((x0 + 20, 225), ctitle, fill=text_muted)
            draw.text((x0 + 20, 252), cval, fill=text_primary)
            draw.text((x0 + 20, 282), csub, fill=text_muted)

        # 2 Supported Produce Category Cards (Fruits and Vegetables)
        cat_w = (width - 60 - 20) // 2
        categories = [
            ("🍎 Fruits (Apple, Banana, Mango, Orange, etc.)", "Evaluates peel surface integrity, moisture retention, ripening, and fungal spots.", "#10B981"),
            ("🥦 Vegetables (Tomato, Potato, Onion, Cucumber, etc.)", "Monitors cellular turgor, leaf wilting, chlorophyll degradation, and bacterial rot.", "#059669"),
        ]
        for i, (cat_name, cat_desc, accent_c) in enumerate(categories):
            x0 = 30 + i * (cat_w + 20)
            x1 = x0 + cat_w
            draw.rounded_rectangle([x0, 330, x1, 420], radius=12, fill=bg_card, outline=border_color, width=2)
            draw.line([(x0, 330), (x1, 330)], fill=accent_c, width=4)
            draw.text((x0 + 20, 348), cat_name, fill=text_primary)
            draw.text((x0 + 20, 380), cat_desc, fill=text_muted)

        # Recent Scans Table Preview
        draw.rounded_rectangle([30, 435, width - 30, 725], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((55, 455), "Live Backend Scan History & Activity Feed", fill=text_primary)

        sample_rows = [
            ("🍎 Fruits (Honeycrisp Apple)", "2026-11-25 11:20", "🟢 FRESH", "94.2% Confidence", "#064E3B", "#34D399"),
            ("🥦 Vegetables (Broccoli Florets)", "2026-11-25 10:45", "🟡 MODERATE", "81.5% Confidence", "#78350F", "#FBBF24"),
            ("🍎 Fruits (Valencia Orange)", "2026-11-25 09:12", "🔴 SPOILED", "96.8% Confidence", "#7F1D1D", "#F87171"),
            ("🥦 Vegetables (English Cucumber)", "2026-11-25 08:30", "🟢 FRESH", "91.0% Confidence", "#064E3B", "#34D399"),
        ]
        for idx, (food, ts, status, conf, bg, fg) in enumerate(sample_rows):
            y = 495 + idx * 54
            draw.rounded_rectangle([50, y, width - 50, y + 44], radius=8, fill=bg_subtle, outline=border_color, width=1)
            draw.text((70, y + 14), food, fill=text_primary)
            draw.text((420, y + 14), ts, fill=text_muted)
            draw.rounded_rectangle([720, y + 8, 850, y + 36], radius=12, fill=bg)
            draw.text((740, y + 13), status, fill=fg)
            draw.text((920, y + 14), conf, fill=text_body)

    elif content_type == "analyzer":
        mid_x = width // 2 - 15
        draw.rounded_rectangle([30, 205, mid_x, 620], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((55, 225), "1. Image Upload & Live Inspection", fill=text_primary)
        draw.rounded_rectangle([55, 265, mid_x - 25, 590], radius=10, fill=bg_subtle, outline=border_color, width=1)
        draw.text((160, 420), "📷 [Drag & drop high-res food photo or capture frame]", fill=text_muted)

        draw.rounded_rectangle([mid_x + 30, 205, width - 30, 620], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((mid_x + 55, 225), "2. Category & Environmental Telemetry", fill=text_primary)
        draw.text((mid_x + 55, 280), "Food Category: 🍎 Fruits (Options: Fruits, Vegetables)", fill=text_body)
        draw.text((mid_x + 55, 330), "Storage Temperature: 4.0 °C (Refrigerated)", fill=text_body)
        draw.text((mid_x + 55, 380), "Storage Environment: Cool & Dry", fill=text_body)
        draw.text((mid_x + 55, 430), "Storage Duration: 2.0 Days", fill=text_body)

        draw.rounded_rectangle([mid_x + 55, 500, width - 55, 560], radius=8, fill="#10B981")
        draw.text((mid_x + 195, 520), "🔍 Analyze Food Freshness", fill="#FFFFFF")

        # Disclaimer
        draw.rounded_rectangle([30, 640, width - 30, 720], radius=10, fill=bg_subtle, outline="#F59E0B", width=1)
        draw.text((50, 665), "⚠️ Important Food Safety Disclaimer: Optical models cannot detect bacterial pathogens. Inspect smell & texture.", fill="#F59E0B")

    elif content_type == "results":
        draw.rounded_rectangle([30, 205, width - 30, 310], radius=14, fill="#064E3B", outline="#10B981", width=2)
        draw.text((60, 225), "NEURAL FRESHNESS CLASSIFICATION", fill="#34D399")
        draw.text((60, 255), "🟢 FRESH · 94.2% Model Classification Confidence", fill="#FFFFFF")
        draw.text((width - 340, 250), "Confidence: 94.2%", fill="#34D399")

        mid_x = width // 2 - 15
        draw.rounded_rectangle([30, 330, mid_x, 570], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((55, 350), "Sample Image & Storage Telemetry", fill=text_primary)
        draw.text((55, 395), "• Category: 🍎 Fruits", fill=text_body)
        draw.text((55, 435), "• Temperature: 4.0 °C", fill=text_body)
        draw.text((55, 475), "• Storage Condition: Refrigerated", fill=text_body)
        draw.text((55, 515), "• Storage Duration: 2.0 Days", fill=text_body)

        draw.rounded_rectangle([mid_x + 30, 330, width - 30, 570], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((mid_x + 55, 350), "Class Probability Distribution", fill=text_primary)
        draw.rounded_rectangle([mid_x + 55, 395, mid_x + 55 + 450, 428], radius=6, fill="#10B981")
        draw.text((mid_x + 70, 404), "Fresh: 94.2%", fill="#FFFFFF")
        draw.rounded_rectangle([mid_x + 55, 445, mid_x + 55 + 60, 478], radius=6, fill="#F59E0B")
        draw.text((mid_x + 70, 454), "Moderate: 4.5%", fill="#FFFFFF")
        draw.rounded_rectangle([mid_x + 55, 495, mid_x + 55 + 25, 528], radius=6, fill="#EF4444")
        draw.text((mid_x + 70, 504), "Spoiled: 1.3%", fill="#FFFFFF")

        # Recommendations
        draw.rounded_rectangle([30, 590, width - 30, 725], radius=12, fill=bg_card, outline=border_color, width=2)
        draw.text((55, 610), "Actionable Cold Chain & Storage Guidelines:", fill=text_primary)
        draw.text((55, 640), "• Store in crisper drawer at 2°C to 4°C to slow natural enzymatic respiration.", fill=text_body)
        draw.text((55, 670), "• Expected optimal shelf life: 5 to 7 days under maintained cold chain.", fill=text_body)
        draw.text((55, 700), "⚠️ Disclaimer: Confidence represents visual model certainty, not a bacteriological safety guarantee.", fill=text_muted)

    elif content_type == "history":
        draw.rounded_rectangle([30, 205, width - 30, 370], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((55, 225), "Visual Analytics: Category Breakdown & Spoilage Donut", fill=text_primary)
        draw.rounded_rectangle([55, 260, width // 2 - 20, 350], radius=8, fill=bg_subtle)
        draw.text((150, 295), "📊 Produce Distribution (Fruits: 65%, Vegetables: 35%)", fill=text_muted)
        draw.rounded_rectangle([width // 2 + 20, 260, width - 55, 350], radius=8, fill=bg_subtle)
        draw.text((width // 2 + 100, 295), "🍩 Spoilage Donut (Fresh, Moderate, Spoiled)", fill=text_muted)

        draw.rounded_rectangle([30, 390, width - 30, 725], radius=14, fill=bg_card, outline=border_color, width=2)
        draw.text((55, 410), "Database Records Explorer & Filtered Queries", fill=text_primary)
        draw.text((55, 450), "Filter Category: [All]   |   Filter Freshness: [All]   |   Search: [Honeycrisp...]", fill=text_muted)

        sample_rows = [
            ("scan_101", "🍎 Fruits", "🟢 Fresh", "94.2%", "4.0°C", "Refrigerated", "2.0 d"),
            ("scan_102", "🥦 Vegetables", "🟡 Moderate", "81.5%", "18.0°C", "Room Temp", "5.0 d"),
            ("scan_103", "🍎 Fruits", "🔴 Spoiled", "96.8%", "22.0°C", "Room Temp", "6.0 d"),
            ("scan_104", "🥦 Vegetables", "🟢 Fresh", "91.0%", "3.5°C", "Refrigerated", "1.0 d"),
        ]
        for idx, (sid, cat, cls, conf, temp, cond, dur) in enumerate(sample_rows):
            y = 495 + idx * 52
            draw.rounded_rectangle([50, y, width - 50, y + 42], radius=8, fill=bg_subtle, outline=border_color, width=1)
            draw.text((70, y + 12), sid, fill="#10B981")
            draw.text((220, y + 12), cat, fill=text_primary)
            draw.text((420, y + 12), cls, fill=text_primary)
            draw.text((580, y + 12), conf, fill=text_muted)
            draw.text((720, y + 12), temp, fill=text_muted)
            draw.text((850, y + 12), cond, fill=text_muted)
            draw.text((1050, y + 12), dur, fill=text_muted)

    elif content_type == "auth":
        # Centered Auth Card
        card_w, card_h = 500, 500
        x0 = (width - card_w) // 2
        y0 = 205
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=16, fill=bg_card, outline=border_color, width=2)

        # Tab Segmented Switcher
        draw.rounded_rectangle([x0 + 40, y0 + 35, x0 + card_w - 40, y0 + 75], radius=8, fill=bg_subtle)
        draw.rounded_rectangle([x0 + 45, y0 + 38, x0 + card_w // 2 - 5, y0 + 72], radius=6, fill="#10B981")
        draw.text((x0 + 95, y0 + 48), "Sign In", fill="#FFFFFF")
        draw.text((x0 + card_w // 2 + 55, y0 + 48), "Sign Up", fill=text_muted)

        # Inputs
        draw.text((x0 + 40, y0 + 100), "Email Address", fill=text_body)
        draw.rounded_rectangle([x0 + 40, y0 + 125, x0 + card_w - 40, y0 + 170], radius=8, fill=bg_subtle, outline=border_color, width=1)
        draw.text((x0 + 55, y0 + 140), "alex.morgan@freshcheck.ai", fill=text_primary)

        draw.text((x0 + 40, y0 + 195), "Password", fill=text_body)
        draw.rounded_rectangle([x0 + 40, y0 + 220, x0 + card_w - 40, y0 + 265], radius=8, fill=bg_subtle, outline=border_color, width=1)
        draw.text((x0 + 55, y0 + 235), "••••••••••••", fill=text_muted)

        # Remember Me & Forgot Password
        draw.text((x0 + 40, y0 + 285), "☑ Remember my session", fill=text_muted)
        draw.text((x0 + card_w - 180, y0 + 285), "Forgot password?", fill="#10B981")

        # Submit Button
        draw.rounded_rectangle([x0 + 40, y0 + 330, x0 + card_w - 40, y0 + 380], radius=8, fill="#10B981")
        draw.text((x0 + 195, y0 + 348), "Sign In to FreshCheck AI", fill="#FFFFFF")

        # Security Note
        draw.text((x0 + 80, y0 + 420), "🔒 Enterprise End-to-End JWT Session Security", fill=text_muted)

    img.save(f"docs/screenshots/{filename}")
    print(f"Generated docs/screenshots/{filename}")


if __name__ == "__main__":
    # Dark Mode Screenshots
    create_mockup("dashboard_dark.png", "Home Dashboard", "Smart Food Freshness Detection & Spoilage Prevention", "dashboard", theme="dark")
    create_mockup("dashboard_view.png", "Home Dashboard", "Smart Food Freshness Detection & Spoilage Prevention", "dashboard", theme="dark")
    create_mockup("analyzer_dark.png", "Food Analyzer", "Multi-Modal Image Capture & Storage Metadata Telemetry", "analyzer", theme="dark")
    create_mockup("analyzer_view.png", "Food Analyzer", "Multi-Modal Image Capture & Storage Metadata Telemetry", "analyzer", theme="dark")
    create_mockup("results_dark.png", "Analysis Results", "Neural Spoilage Tiers, Probability Breakdown & Storage Guidelines", "results", theme="dark")
    create_mockup("results_view.png", "Analysis Results", "Neural Spoilage Tiers, Probability Breakdown & Storage Guidelines", "results", theme="dark")
    create_mockup("history_dark.png", "Scan Analytics", "Historical Trends, Class Donut & Filtered Search", "history", theme="dark")
    create_mockup("auth_signin.png", "User Authentication", "Secure Sign In with JWT Session Tokens", "auth", theme="dark")

    # Light Mode Screenshots
    create_mockup("dashboard_light.png", "Home Dashboard", "Smart Food Freshness Detection & Spoilage Prevention", "dashboard", theme="light")
