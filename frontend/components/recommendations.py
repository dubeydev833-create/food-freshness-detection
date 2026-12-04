"""Storage recommendations for FreshCheck AI produce classification."""

from typing import Any, Dict, List, Optional


RECOMMENDATIONS_DATABASE: Dict[str, Dict[str, List[str]]] = {
    "Fruits": {
        "Fresh": [
            "Store fruit according to its type; some fruits benefit from refrigeration while others ripen best at room temperature.",
            "Keep ethylene-producing fruits, such as apples and bananas, separate from ethylene-sensitive produce.",
            "Wash berries and grapes shortly before consumption rather than before storage.",
            "Check stored fruit regularly for bruising, mold, or signs of deterioration.",
        ],
        "Spoiled": [
            "Do not consume fruit that appears spoiled or has visible mold.",
            "Discard soft fruits with visible mold rather than cutting away the affected area.",
            "Clean storage containers and surfaces that contacted spoiled fruit.",
            "Inspect nearby fruit for signs of deterioration.",
        ],
    },
    "Vegetables": {
        "Fresh": [
            "Store vegetables according to their type and recommended storage conditions.",
            "Keep leafy greens in the refrigerator in a clean container with suitable ventilation.",
            "Store potatoes in a cool, dark, dry place away from direct sunlight.",
            "Avoid storing wet vegetables in sealed containers for extended periods.",
        ],
        "Spoiled": [
            "Do not consume vegetables that show clear signs of spoilage.",
            "Discard vegetables with visible mold, sliminess, or an unpleasant odor.",
            "Clean storage containers and surfaces that contacted spoiled vegetables.",
            "Inspect nearby vegetables for signs of deterioration.",
        ],
    },
}


def get_storage_recommendations(
    category: str,
    predicted_class: str,
    temperature_celsius: Optional[float] = None,
    storage_condition: Optional[str] = None,
) -> Dict[str, Any]:
    """Return produce storage recommendations for Fresh or Spoiled predictions.

    Args:
        category: Supported food category ('Fruits' or 'Vegetables').
        predicted_class: Model prediction ('Fresh' or 'Spoiled').
        temperature_celsius: Optional observed storage temperature.
        storage_condition: Optional storage condition supplied by the user.

    Returns:
        A dictionary containing the category, prediction, action items,
        and any applicable temperature alert.
    """
    category_data = RECOMMENDATIONS_DATABASE.get(category)
    if category_data is None:
        tips = ["No tailored recommendations are available for this category."]
    else:
        tips = category_data.get(predicted_class)
        if tips is None:
            tips = ["No tailored recommendations are available for this prediction."]

    temp_alert = None
    if (
        temperature_celsius is not None
        and predicted_class == "Fresh"
        and temperature_celsius > 25.0
    ):
        temp_alert = (
            f"High storage temperature: {temperature_celsius}°C may accelerate "
            "produce deterioration. Follow storage guidance for the specific "
            "fruit or vegetable. A Fresh prediction does not guarantee food safety."
        )

    return {
        "category": category,
        "predicted_class": predicted_class,
        "action_items": tips,
        "temperature_alert": temp_alert,
    }