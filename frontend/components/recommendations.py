"""Actionable Produce Storage and Handling Recommendations for FreshCheck AI.

Provides tailored, science-backed storage guidelines for the 6 supported food categories:
Apple, Banana, Cucumber, Orange, Potato, and Tomato.
Binary classifications: Fresh vs. Spoiled.
"""

from typing import Any, Dict, List, Optional

# Food-Specific Recommendations Database (Binary: Fresh & Spoiled)
RECOMMENDATIONS_DATABASE: Dict[str, Dict[str, List[str]]] = {
    "Apple": {
        "Fresh": [
            "Store in the refrigerator crisper drawer at 1°C to 4°C (34°F - 39°F) with high humidity.",
            "Apples emit high levels of ethylene gas; store separately from ethylene-sensitive produce like cucumbers and greens.",
            "Keep unwashed until ready to eat; expected shelf life is 3 to 6 weeks under proper refrigeration.",
            "Inspect stems and calyx regularly to ensure no latent fungal development.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Discard immediately into municipal compost or sealed waste.",
            "Fungal blue/gray mold (Penicillium expansum) produces patulin mycotoxins that diffuse into surrounding tissue.",
            "Never simply cut out rot spots on soft decayed apples; discard the entire fruit to avoid toxin ingestion.",
            "Sanitize surrounding storage bins or bowls to prevent airborne spore transmission to healthy apples.",
        ],
    },
    "Banana": {
        "Fresh": [
            "Store at room temperature (15°C to 20°C / 59°F - 68°F) in a well-ventilated fruit hanger.",
            "Avoid storing unripened bananas below 12°C (54°F); chilling temperatures disrupt ripening enzymes and cause peel graying.",
            "Wrap stem crowns in plastic wrap to slow ethylene emission and prolong firmness by 3 to 5 days.",
            "Once fully ripened with sugar spots, bananas can be refrigerated for 2 to 3 days (peel will darken, but pulp stays firm).",
        ],
        "Spoiled": [
            "DO NOT CONSUME if pulp is watery, black, sour-smelling, or showing white/gray mold along the crown.",
            "Severely darkened bananas with no mold can be frozen for baking, but discard if fermented or rancid odors exist.",
            "Crown rot fungus can penetrate into the stem end; discard immediately if decay is moist or leaking.",
            "Clean fruit stands thoroughly to avoid attracting fruit flies (Drosophila melanogaster).",
        ],
    },
    "Cucumber": {
        "Fresh": [
            "Store at 10°C to 12°C (50°F - 54°F) in the warmest part of the refrigerator (middle shelf or door).",
            "Cucumbers are highly chilling-sensitive; temperatures below 7°C cause watery pitting and accelerated breakdown.",
            "Keep dry and loosely wrapped in a paper towel to absorb surface condensation.",
            "Keep strictly away from ethylene-emitting apples, bananas, and tomatoes to prevent yellowing.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Bacterial soft rot (Pectobacterium carotovorum) produces foul odors and liquid breakdown.",
            "Water-soaked sunken pits, soft slimy ends, or yellow/white mold indicate unsafe microbial decomposition.",
            "Discard immediately; do not consume even if only one end appears mushy, as bacteria traverse cucumber water channels.",
            "Wash and sanitize storage drawers with soapy water and diluted vinegar.",
        ],
    },
    "Orange": {
        "Fresh": [
            "Store in a cool, well-ventilated basket at room temperature for 1 week, or in the refrigerator crisper for 3 to 4 weeks.",
            "Keep at 4°C to 7°C (39°F - 45°F) with moderate humidity; avoid sealed airtight plastic bags that trap moisture.",
            "Ensure good airflow to prevent surface rind moisture buildup.",
            "Wipe clean and dry if condensation develops on the peel.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Green or blue-green powdery mold (Penicillium digitatum/italicum) releases millions of spores.",
            "Soft, collapsed watery rind areas indicate fungal penetration into internal juice vesicles.",
            "Carefully bag and discard without shaking to prevent dispersing airborne mold spores onto other citrus.",
            "Wipe and disinfect any shelves or containers that were in contact with the spoiled citrus.",
        ],
    },
    "Potato": {
        "Fresh": [
            "Store in a cool, dark, well-ventilated dry pantry at 7°C to 10°C (45°F - 50°F).",
            "Never store potatoes in the refrigerator; cold temperatures trigger cold-induced sweetening (converting starch to reducing sugars).",
            "Shield strictly from sunlight and fluorescent light to prevent chlorophyll formation and toxic solanine accumulation.",
            "Store away from onions, as both produce volatile compounds that mutually accelerate sprouting.",
        ],
        "Spoiled": [
            "CRITICAL WARNING: DO NOT CONSUME green, extensively sprouted, soft, or foul-smelling potatoes.",
            "Green skin and shoots indicate toxic glycoalkaloids (solanine and chaconine), which cause severe neurological and gastrointestinal illness.",
            "Solanine is heat-stable and CANNOT be destroyed by boiling, baking, or frying.",
            "Black heart rot, wet slimy decomposition, or deep black hollows require immediate disposal.",
        ],
    },
    "Tomato": {
        "Fresh": [
            "Store unwashed, stem-side down at room temperature (18°C to 22°C / 65°F - 72°F) away from direct sunlight.",
            "Avoid refrigerating fresh tomatoes; temperatures below 12°C destroy volatile aromatic compounds and create a mealy texture.",
            "Only refrigerate fully ripe, sliced tomatoes in an airtight glass container, and consume within 2 days.",
            "Keep away from excessive humidity to prevent blossom-end mold.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Soft watery lesions, white/black mold near the stem, or sour fermented aroma indicate spoilage.",
            "Sunken dark circular lesions (Alternaria rot) indicate deep fungal penetration into the pericarp.",
            "Discard spoiled tomatoes immediately into organic compost or waste.",
            "Sanitize prep boards and countertops to prevent cross-contamination with fresh produce.",
        ],
    },
    # General produce fallbacks
    "Fruits": {
        "Fresh": [
            "Store in the crisper drawer at 2°C to 4°C to slow natural enzymatic respiration.",
            "Keep ethylene emitters (apples, bananas) separate from sensitive produce.",
            "Expected shelf life: 5 to 7 days under maintained cold storage.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Discard immediately into compost or sealed waste.",
            "Fungal mold mycelia penetrate deep into watery fruit tissues.",
        ],
    },
    "Vegetables": {
        "Fresh": [
            "Keep in high-humidity crisper drawer with appropriate ventilation.",
            "Optimal temperature for most fresh produce is 1°C to 4°C.",
        ],
        "Spoiled": [
            "DO NOT CONSUME. Bacterial soft rot and fungal decay can cause foodborne illness.",
            "Discard safely and sanitize storage drawer.",
        ],
    },
}


def get_storage_recommendations(
    category: str,
    predicted_class: str,
    temperature_celsius: Optional[float] = None,
    storage_condition: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve tailored storage recommendations for the specified food category.

    Args:
        category: Food category ('Apple', 'Banana', 'Cucumber', 'Orange', 'Potato', 'Tomato').
        predicted_class: Binary predicted class ('Fresh' or 'Spoiled').
        temperature_celsius: Optional observed ambient temperature in Celsius.
        storage_condition: Optional current storage method.

    Returns:
        Dict[str, Any]: Structured recommendations, action items, and temperature warnings.
    """
    clean_cat = category.strip().capitalize() if category else "Apple"
    cat_data = RECOMMENDATIONS_DATABASE.get(clean_cat, RECOMMENDATIONS_DATABASE.get("Apple", {}))

    # Binary classification: map to Fresh or Spoiled
    status_key = "Fresh" if predicted_class == "Fresh" else "Spoiled"
    tips = cat_data.get(status_key, cat_data.get("Fresh", []))

    # Temperature alert checks specific to produce category
    temp_alert = None
    if temperature_celsius is not None:
        if temperature_celsius <= 0.0:
            temp_alert = (
                f"❄️ **Freezing Risk Alert**: Storing at {temperature_celsius}°C causes cellular ice rupture and complete textural breakdown. "
                f"Do not freeze fresh produce unless properly blanched."
            )
        elif status_key == "Fresh":
            if clean_cat == "Meat" and 4.0 <= temperature_celsius <= 60.0:
                temp_alert = f"⚠️ **Danger Zone**: Storing meat at {temperature_celsius}°C promotes rapid bacterial proliferation."
            elif clean_cat in ("Banana", "Tomato") and temperature_celsius < 10.0:
                temp_alert = (
                    f"❄️ **Chilling Injury Alert**: Storing {clean_cat} at {temperature_celsius}°C causes chilling injury, "
                    f"disrupting natural ripening and degrading texture. Move to room temperature (15°C - 20°C)."
                )
            elif clean_cat == "Potato" and temperature_celsius < 6.0:
                temp_alert = (
                    f"❄️ **Cold Storage Risk**: Storing potatoes at {temperature_celsius}°C triggers cold-induced sweetening, "
                    f"converting starch to toxic reducing sugars. Store in a dark pantry at 7°C - 10°C."
                )
            elif clean_cat == "Cucumber" and temperature_celsius < 7.0:
                temp_alert = (
                    f"❄️ **Chilling Sensitivity**: Cucumbers develop water-soaked pitting below 7°C. Move to a warmer fridge shelf."
                )
            elif temperature_celsius > 25.0:
                temp_alert = (
                    f"🌡️ **High Ambient Temperature**: Storing at {temperature_celsius}°C accelerates respiration and spoilage. "
                    f"Transfer to a cooler environment."
                )

    return {
        "category": clean_cat,
        "predicted_class": status_key,
        "action_items": tips,
        "temperature_alert": temp_alert,
    }
