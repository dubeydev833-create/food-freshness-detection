"""Actionable Produce Storage and Handling Recommendations for FreshCheck AI."""

from typing import Any, Dict, List, Optional

# Produce Recommendations Database (Fruits and Vegetables)
RECOMMENDATIONS_DATABASE: Dict[str, Dict[str, List[str]]] = {
    "Fruits": {
        "Fresh": [
            "Store in refrigerator crisper drawer at 2°C to 4°C to slow natural enzymatic ripening.",
            "Keep high ethylene-producing fruits (e.g., apples, bananas, mangoes) isolated from sensitive produce.",
            "Keep citrus (oranges, lemons) in a ventilated mesh basket; avoid sealed plastic bags.",
            "Do not wash delicate fruits or berries until immediately prior to consumption to prevent fungal mold proliferation.",
            "Expected shelf life: 5 to 7 days under maintained cold chain conditions.",
        ],
        "Moderate": [
            "Consume within 24 to 48 hours before progressive softening advances into decay.",
            "Ideal for processing into smoothies, fruit compotes, baked pastries, or homemade preserves.",
            "Check peel surface for soft spots, bruising, or fungal colonization before slicing.",
            "Store in an airtight container in the refrigerator to isolate ethylene release and odor.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Discard immediately or deposit into municipal compost.",
            "Never slice away mold from soft, watery fruits; fungal mycelium roots penetrate deep into inner tissues.",
            "Sanitize surrounding fruit bowls or crisper bins with vinegar/soap solution to neutralize spores.",
            "Inspect adjacent fruits for airborne mold spore transmission.",
        ],
    },
    "Vegetables": {
        "Fresh": [
            "Store leafy greens (spinach, lettuce) in high-humidity crisper drawers lined with dry paper towels.",
            "Keep nightshades and root produce (tomatoes, potatoes, onions) in a cool, dark, dry pantry with good airflow.",
            "Optimal temperature for most fresh green vegetables is 1°C to 4°C.",
            "Maintain ventilation; avoid sealing moist vegetables in unperforated plastic bags.",
            "Store cucumbers and bell peppers in the front or door section of the fridge to prevent chilling injury.",
        ],
        "Moderate": [
            "Consume within 24 to 36 hours. Best utilized in cooked stir-fries, soups, stews, or roasting.",
            "If leafy greens or carrots are slightly wilted but have no sliminess, revive in an ice-water bath for 15 minutes.",
            "Blanch and freeze if immediate cooking is not planned.",
            "Inspect stems, core, and leaves closely for microbial sliminess or sour odors.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. High bacterial loads and soft-rot pathogens can cause gastrointestinal illness.",
            "Bacterial sliminess, black decay spots, and foul sulfurous odor indicate advanced decomposition.",
            "Discard safely; do not feed spoiled vegetables to domestic pets or livestock.",
            "Wash and sanitize the crisper drawer thoroughly to prevent bacterial biofilm buildup.",
        ],
    },
}

# Legacy Recommendations (Preserved strictly for backward compatibility with historical records)
LEGACY_RECOMMENDATIONS_DATABASE: Dict[str, Dict[str, List[str]]] = {
    "Meat": {
        "Fresh": [
            "[Legacy Record] Store below 3°C (37°F) on lowest shelf. Cook poultry within 1-2 days.",
            "Wash surfaces and hands thoroughly with warm soapy water after handling.",
        ],
        "Moderate": [
            "[Legacy Record] Inspect texture and odor. Cook thoroughly to minimum safe internal temperature.",
            "Do not refreeze; consume immediately today.",
        ],
        "Spoiled": [
            "[Legacy Record] CRITICAL HAZARD: DO NOT TASTE OR CONSUME UNDER ANY CIRCUMSTANCES.",
            "Dispose of securely in sealed trash.",
        ],
    },
    "Dairy": {
        "Fresh": [
            "[Legacy Record] Store at <= 4°C (40°F) in main refrigerator body.",
            "Keep containers tightly sealed to prevent oxidation and odor absorption.",
        ],
        "Moderate": [
            "[Legacy Record] Inspect for acidity or curdling. Use promptly in cooked recipes.",
            "Discard if sour aroma or phase separation is present.",
        ],
        "Spoiled": [
            "[Legacy Record] DO NOT CONSUME. Sour odor, curdling, or mold colonies indicate spoilage.",
            "Discard product immediately.",
        ],
    },
}


def get_storage_recommendations(
    category: str,
    predicted_class: str,
    temperature_celsius: Optional[float] = None,
    storage_condition: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve tailored storage recommendations and safety guidelines for produce.

    Args:
        category: Food category ('Fruits', 'Vegetables', or legacy 'Meat', 'Dairy').
        predicted_class: Predicted class ('Fresh', 'Moderate', 'Spoiled').
        temperature_celsius: Optional observed ambient temperature in Celsius.
        storage_condition: Optional current storage method.

    Returns:
        Dict[str, Any]: Structured tips, hazard warning, and temperature guidance.
    """
    if category in RECOMMENDATIONS_DATABASE:
        cat_data = RECOMMENDATIONS_DATABASE[category]
    elif category in LEGACY_RECOMMENDATIONS_DATABASE:
        cat_data = LEGACY_RECOMMENDATIONS_DATABASE[category]
    else:
        cat_data = RECOMMENDATIONS_DATABASE["Fruits"]

    tips = cat_data.get(predicted_class, cat_data.get("Fresh", []))

    # Temperature alert check
    temp_alert = None
    if temperature_celsius is not None:
        if predicted_class in ("Fresh", "Moderate") and temperature_celsius > 8.0 and category in ("Meat", "Dairy"):
            temp_alert = (
                f"⚠️ **Temperature Warning**: Observed temperature of {temperature_celsius}°C is within the food "
                f"safety Danger Zone (5°C - 60°C). {category} must be held below 4°C to prevent bacterial growth."
            )
        elif temperature_celsius > 25.0 and predicted_class == "Fresh":
            temp_alert = (
                f"🌡️ **High Ambient Temperature**: Storing produce at {temperature_celsius}°C accelerates "
                f"enzymatic ripening and cellular moisture loss. Transfer to a cool environment or crisper promptly."
            )
        elif temperature_celsius < 0.0 and category == "Vegetables":
            temp_alert = (
                f"❄️ **Freezing Risk**: Sub-zero temperature ({temperature_celsius}°C) will rupture vegetable cell walls, "
                f"causing severe water-soaking and loss of crispness upon thawing."
            )

    return {
        "category": category,
        "predicted_class": predicted_class,
        "action_items": tips,
        "temperature_alert": temp_alert,
    }
