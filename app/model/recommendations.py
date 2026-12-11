from itertools import product

import numpy as np
import colour
import matplotlib.colors as mcolors


OCCASIONS = ["Casual", "Work", "Formal", "Party", "Sport"]

OCCASION_COLORS = {
    "Casual": ["White", "Black", "Blue", "Gray", "Beige", "Brown", "Green"],
    "Work": ["Black", "White", "Gray", "Dark Gray", "Beige", "Blue", "Brown"],
    "Formal": ["Black", "White", "Gray", "Dark Gray", "Beige", "Navy", "Brown"],
    "Party": ["Black", "Red", "Pink", "Purple", "Blue", "White", "Gold"],
    "Sport": ["Black", "White", "Blue", "Gray", "Red", "Green"]
}

OCCASION_CATEGORY_WEIGHTS = {
    "Casual": {"Topwear": 1.0, "Bottomwear": 1.0, "Shoes": 1.0, "Bags": 0.8, "Dress": 1.0},
    "Work": {"Topwear": 1.0, "Bottomwear": 1.0, "Shoes": 1.0, "Bags": 0.9, "Dress": 1.0},
    "Formal": {"Topwear": 1.0, "Bottomwear": 1.0, "Shoes": 1.0, "Bags": 0.9, "Dress": 1.0},
    "Party": {"Topwear": 1.0, "Bottomwear": 1.0, "Shoes": 1.0, "Bags": 0.9, "Dress": 1.0},
    "Sport": {"Topwear": 1.0, "Bottomwear": 1.0, "Shoes": 1.0, "Bags": 0.7, "Dress": 0.3}
}


def rgb_to_lab(rgb):
    rgb = np.array(rgb, dtype=float) / 255.0
    xyz = colour.sRGB_to_XYZ(rgb)
    return colour.XYZ_to_Lab(xyz)


def hex_to_rgb(hex_color):
    if not hex_color:
        return None
    try:
        rgb = mcolors.to_rgb(hex_color)
        return tuple(round(value * 255) for value in rgb)
    except (ValueError, TypeError):
        return None


def calculate_delta_e(rgb1, rgb2):
    lab1 = rgb_to_lab(rgb1)
    lab2 = rgb_to_lab(rgb2)
    return float(colour.delta_E(lab1, lab2, method="CIE 2000"))


def is_neutral_color(rgb):
    lab = rgb_to_lab(rgb)
    chroma = np.sqrt(lab[1] ** 2 + lab[2] ** 2)
    return chroma < 18


def get_occasion_reference_colors(occasion):
    reference_colors = []
    for color_name in OCCASION_COLORS[occasion]:
        try:
            rgb = mcolors.to_rgb(color_name.replace(" ", ""))
            reference_colors.append(
                tuple(round(value * 255) for value in rgb)
            )
        except ValueError:
            continue
    return reference_colors


def calculate_color_compatibility(colors, occasion):
    if len(colors) < 2:
        return 1.0

    valid_colors = [hex_to_rgb(color) for color in colors]
    valid_colors = [color for color in valid_colors if color is not None]

    if len(valid_colors) < 2:
        return 0.5

    pair_scores = []
    for i in range(len(valid_colors)):
        for j in range(i + 1, len(valid_colors)):
            color1, color2 = valid_colors[i], valid_colors[j]
            if is_neutral_color(color1) or is_neutral_color(color2):
                score = 0.95
            else:
                score = np.exp(-calculate_delta_e(color1, color2) / 35.0)
            pair_scores.append(float(score))

    harmony_score = sum(pair_scores) / len(pair_scores)
    reference_colors = get_occasion_reference_colors(occasion)
    occasion_scores = []

    for item_color in valid_colors:
        distances = [
            calculate_delta_e(item_color, reference_color)
            for reference_color in reference_colors
        ]
        if distances:
            occasion_scores.append(
                float(np.exp(-min(distances) / 45.0))
            )

    occasion_color_score = (
        sum(occasion_scores) / len(occasion_scores)
        if occasion_scores else 0.5
    )

    return float(harmony_score * 0.75 + occasion_color_score * 0.25)


def calculate_occasion_suitability(items, occasion):
    if occasion not in OCCASIONS:
        raise ValueError(f"Unsupported occasion: {occasion}")
    if not items:
        return 0.0

    weights = OCCASION_CATEGORY_WEIGHTS[occasion]
    scores = [
        weights.get(item.get("category"), 0.5)
        for item in items
    ]
    return sum(scores) / len(scores)


def calculate_outfit_score(items, occasion):
    colors = [item.get("color_hex") for item in items]
    color_score = calculate_color_compatibility(colors, occasion)
    occasion_score = calculate_occasion_suitability(items, occasion)
    final_score = color_score * 0.60 + occasion_score * 0.40

    return {
        "color_score": color_score,
        "occasion_score": occasion_score,
        "final_score": final_score
    }


def get_required_categories(selected_category):
    outfit_rules = {
        "Topwear": ["Bottomwear", "Shoes", "Bags"],
        "Bottomwear": ["Topwear", "Shoes", "Bags"],
        "Shoes": ["Topwear", "Bottomwear", "Bags"],
        "Bags": ["Topwear", "Bottomwear", "Shoes"],
        "Dress": ["Shoes", "Bags"]
    }

    if selected_category not in outfit_rules:
        raise ValueError(f"Unsupported category: {selected_category}")

    return outfit_rules[selected_category]


def generate_outfit_combinations(wardrobe_items, selected_item):
    """
    Generate unique combinations using distinct wardrobe database IDs.
    The selected item is fixed in every outfit; the other pieces vary.
    """
    required_categories = get_required_categories(
        selected_item["category"]
    )

    # Remove duplicate records with the same database ID.
    unique_items = {}
    for item in wardrobe_items:
        unique_items[item["id"]] = item
    wardrobe_items = list(unique_items.values())

    category_options = []
    for category in required_categories:
        available_items = [
            item for item in wardrobe_items
            if item.get("category") == category
            and item.get("id") != selected_item.get("id")
        ]

        if not available_items:
            return []

        category_options.append(available_items)

    combinations = []
    seen_signatures = set()

    for combination in product(*category_options):
        outfit = [selected_item] + list(combination)

        # The selected base item is common by design.
        # Distinctness is determined by all accompanying item IDs.
        signature = tuple(
            item["id"] for item in combination
        )

        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)
        combinations.append(outfit)

    return combinations


def get_top_recommendations(wardrobe_items, selected_item, occasion):
    if occasion not in OCCASIONS:
        raise ValueError(f"Unsupported occasion: {occasion}")

    combinations = generate_outfit_combinations(
        wardrobe_items,
        selected_item
    )

    recommendations = []
    seen_signatures = set()

    for outfit in combinations:
        # Final safety check: never return the same set of pieces twice.
        signature = tuple(sorted(
            item["id"] for item in outfit
        ))
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        scores = calculate_outfit_score(outfit, occasion)
        recommendations.append({
            "items": outfit,
            "color_score": scores["color_score"],
            "occasion_score": scores["occasion_score"],
            "final_score": scores["final_score"]
        })

    recommendations.sort(
        key=lambda result: result["final_score"],
        reverse=True
    )

    # Return up to three genuinely distinct outfits.
    # If the wardrobe only allows one or two combinations,
    # return only those available rather than duplicating them.
    return recommendations[:3]
