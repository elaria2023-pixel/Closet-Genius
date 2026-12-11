
from itertools import product
import colorsys

import numpy as np
import colour
import matplotlib.colors as mcolors


OCCASIONS = ["Casual", "Work", "Formal", "Party", "Sport"]


# Occasion-specific color palettes.
# HEX values are used to calculate how suitable each clothing color is.
OCCASION_PALETTES = {
    "Casual": [
        "#FFFFFF", "#000000", "#808080", "#4682B4",
        "#6495ED", "#D2B48C", "#A0522D", "#556B2F",
        "#8FBC8F", "#F5F5DC", "#C0C0C0"
    ],

    "Work": [
        "#000000", "#FFFFFF", "#36454F", "#808080",
        "#708090", "#000080", "#191970", "#D2B48C",
        "#8B4513", "#F5F5DC", "#2F4F4F"
    ],

    "Formal": [
        "#000000", "#FFFFFF", "#191970", "#36454F",
        "#808080", "#C0C0C0", "#D2B48C", "#800020",
        "#556B2F", "#F5F5DC", "#483D8B"
    ],

    "Party": [
        "#000000", "#FFFFFF", "#DC143C", "#FF1493",
        "#800080", "#4B0082", "#4169E1", "#FFD700",
        "#C0C0C0", "#008080", "#800020"
    ],

    "Sport": [
        "#000000", "#FFFFFF", "#0000FF", "#4169E1",
        "#00BFFF", "#FF0000", "#32CD32", "#808080",
        "#FFA500", "#008080", "#1E90FF"
    ]
}


OCCASION_CATEGORY_WEIGHTS = {
    "Casual": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.9,
        "Dress": 1.0
    },

    "Work": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.9,
        "Dress": 0.95
    },

    "Formal": {
        "Topwear": 0.95,
        "Bottomwear": 0.9,
        "Shoes": 1.0,
        "Bags": 0.95,
        "Dress": 1.0
    },

    "Party": {
        "Topwear": 1.0,
        "Bottomwear": 0.95,
        "Shoes": 1.0,
        "Bags": 1.0,
        "Dress": 1.0
    },

    "Sport": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.7,
        "Dress": 0.25
    }
}


# --------------------------------------------------
# COLOR CONVERSION
# --------------------------------------------------

def hex_to_rgb(hex_color):
    if not hex_color:
        return None

    try:
        rgb = mcolors.to_rgb(hex_color)

        return tuple(
            round(value * 255)
            for value in rgb
        )

    except (ValueError, TypeError):
        return None


def rgb_to_lab(rgb):
    rgb = np.array(rgb, dtype=float) / 255.0

    xyz = colour.sRGB_to_XYZ(rgb)

    return colour.XYZ_to_Lab(xyz)


def calculate_delta_e(rgb1, rgb2):
    lab1 = rgb_to_lab(rgb1)
    lab2 = rgb_to_lab(rgb2)

    return float(
        colour.delta_E(
            lab1,
            lab2,
            method="CIE 2000"
        )
    )


def is_neutral_color(rgb):
    lab = rgb_to_lab(rgb)

    chroma = np.sqrt(
        lab[1] ** 2 + lab[2] ** 2
    )

    return chroma < 18


# --------------------------------------------------
# COLOR HARMONY
# --------------------------------------------------

def calculate_hue_difference(rgb1, rgb2):
    color1 = tuple(value / 255 for value in rgb1)
    color2 = tuple(value / 255 for value in rgb2)

    hue1 = colorsys.rgb_to_hsv(*color1)[0] * 360
    hue2 = colorsys.rgb_to_hsv(*color2)[0] * 360

    difference = abs(hue1 - hue2)

    return min(difference, 360 - difference)


def calculate_pair_harmony(rgb1, rgb2):

    neutral1 = is_neutral_color(rgb1)
    neutral2 = is_neutral_color(rgb2)

    if neutral1 and neutral2:
        return 0.98

    if neutral1 or neutral2:
        return 0.93

    hue_difference = calculate_hue_difference(
        rgb1,
        rgb2
    )

    # Preferred color relationships:
    # Similar, analogous, complementary and opposite colors.
    preferred_differences = [
        0, 20, 30, 150, 160, 180
    ]

    closest_difference = min(
        abs(hue_difference - target)
        for target in preferred_differences
    )

    hue_score = np.exp(
        -closest_difference / 35.0
    )

    # A small additional check for visual color distance.
    delta_e = calculate_delta_e(rgb1, rgb2)

    distance_score = np.exp(
        -delta_e / 100.0
    )

    return float(
        hue_score * 0.75 +
        distance_score * 0.25
    )


def calculate_color_harmony(colors):

    valid_colors = [
        hex_to_rgb(color)
        for color in colors
    ]

    valid_colors = [
        color for color in valid_colors
        if color is not None
    ]

    if len(valid_colors) < 2:
        return 0.5

    pair_scores = []

    for i in range(len(valid_colors)):

        for j in range(i + 1, len(valid_colors)):

            score = calculate_pair_harmony(
                valid_colors[i],
                valid_colors[j]
            )

            pair_scores.append(score)

    return float(
        sum(pair_scores) / len(pair_scores)
    )


# --------------------------------------------------
# OCCASION COLOR SUITABILITY
# --------------------------------------------------

def calculate_occasion_color_score(colors, occasion):

    palette = OCCASION_PALETTES[occasion]

    reference_colors = [
        hex_to_rgb(color)
        for color in palette
    ]

    reference_colors = [
        color for color in reference_colors
        if color is not None
    ]

    item_colors = [
        hex_to_rgb(color)
        for color in colors
    ]

    item_colors = [
        color for color in item_colors
        if color is not None
    ]

    if not item_colors or not reference_colors:
        return 0.5

    scores = []

    for item_color in item_colors:

        distances = [
            calculate_delta_e(
                item_color,
                reference_color
            )
            for reference_color in reference_colors
        ]

        closest_distance = min(distances)

        score = np.exp(
            -closest_distance / 38.0
        )

        scores.append(float(score))

    return float(
        sum(scores) / len(scores)
    )


# --------------------------------------------------
# OCCASION SUITABILITY
# --------------------------------------------------

def calculate_occasion_suitability(items, occasion):

    if occasion not in OCCASIONS:
        raise ValueError(
            f"Unsupported occasion: {occasion}"
        )

    if not items:
        return 0.0

    weights = OCCASION_CATEGORY_WEIGHTS[occasion]

    scores = [
        weights.get(
            item.get("category"),
            0.5
        )
        for item in items
    ]

    return float(
        sum(scores) / len(scores)
    )


# --------------------------------------------------
# COMPLETE OUTFIT SCORING
# --------------------------------------------------

def calculate_outfit_score(items, occasion):

    colors = [
        item.get("color_hex")
        for item in items
    ]

    # General compatibility between outfit colors.
    harmony_score = calculate_color_harmony(
        colors
    )

    # How well the colors fit the selected occasion.
    occasion_color_score = calculate_occasion_color_score(
        colors,
        occasion
    )

    # Category suitability for the occasion.
    category_score = calculate_occasion_suitability(
        items,
        occasion
    )

    # Combined color score.
    color_score = (
        harmony_score * 0.65 +
        occasion_color_score * 0.35
    )

    # Occasion score.
    occasion_score = (
        occasion_color_score * 0.75 +
        category_score * 0.25
    )

    # Final score.
    final_score = (
        color_score * 0.55 +
        occasion_score * 0.45
    )

    return {
        "color_score": float(color_score),
        "occasion_score": float(occasion_score),
        "final_score": float(final_score)
    }


# --------------------------------------------------
# OUTFIT CATEGORY RULES
# --------------------------------------------------

def get_required_categories(selected_category):

    outfit_rules = {

        "Topwear": [
            "Bottomwear",
            "Shoes",
            "Bags"
        ],

        "Bottomwear": [
            "Topwear",
            "Shoes",
            "Bags"
        ],

        "Shoes": [
            "Topwear",
            "Bottomwear",
            "Bags"
        ],

        "Bags": [
            "Topwear",
            "Bottomwear",
            "Shoes"
        ],

        "Dress": [
            "Shoes",
            "Bags"
        ]
    }

    if selected_category not in outfit_rules:
        raise ValueError(
            f"Unsupported category: {selected_category}"
        )

    return outfit_rules[selected_category]


# --------------------------------------------------
# GENERATE OUTFIT COMBINATIONS
# --------------------------------------------------

def generate_outfit_combinations(
    wardrobe_items,
    selected_item
):

    required_categories = get_required_categories(
        selected_item["category"]
    )

    # Remove duplicate database records.
    unique_items = {}

    for item in wardrobe_items:

        item_id = item.get("id")

        if item_id is not None:
            unique_items[item_id] = item

    wardrobe_items = list(
        unique_items.values()
    )

    category_options = []

    for category in required_categories:

        available_items = [

            item for item in wardrobe_items

            if item.get("category") == category

            and item.get("id") != selected_item.get("id")
        ]

        if not available_items:
            return []

        category_options.append(
            available_items
        )

    combinations = []

    seen_signatures = set()

    for combination in product(*category_options):

        outfit = [
            selected_item
        ] + list(combination)

        signature = tuple(
            item.get("id")
            for item in combination
        )

        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)

        combinations.append(outfit)

    return combinations


# --------------------------------------------------
# OUTFIT DIVERSITY
# --------------------------------------------------

def calculate_diversity(outfit, selected_outfits, selected_id):

    current_ids = {
        item.get("id")
        for item in outfit
        if item.get("id") != selected_id
    }

    if not selected_outfits:
        return 1.0

    diversity_scores = []

    for previous_outfit in selected_outfits:

        previous_ids = {
            item.get("id")
            for item in previous_outfit
            if item.get("id") != selected_id
        }

        union = current_ids | previous_ids
        intersection = current_ids & previous_ids

        if not union:
            diversity = 0.0
        else:
            diversity = 1 - (
                len(intersection) / len(union)
            )

        diversity_scores.append(diversity)

    return float(
        sum(diversity_scores) /
        len(diversity_scores)
    )


# --------------------------------------------------
# SELECT TOP THREE RECOMMENDATIONS
# --------------------------------------------------

def get_top_recommendations(
    wardrobe_items,
    selected_item,
    occasion
):

    if occasion not in OCCASIONS:
        raise ValueError(
            f"Unsupported occasion: {occasion}"
        )

    combinations = generate_outfit_combinations(
        wardrobe_items,
        selected_item
    )

    scored_recommendations = []

    seen_signatures = set()

    for outfit in combinations:

        signature = tuple(sorted(
            item.get("id")
            for item in outfit
        ))

        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)

        scores = calculate_outfit_score(
            outfit,
            occasion
        )

        scored_recommendations.append({

            "items": outfit,

            "color_score": scores["color_score"],

            "occasion_score": scores["occasion_score"],

            "final_score": scores["final_score"]

        })

    # Start with the highest-scoring outfit.
    scored_recommendations.sort(
        key=lambda result: result["final_score"],
        reverse=True
    )

    # Greedily select up to three different outfits.
    selected_recommendations = []

    remaining = scored_recommendations.copy()

    selected_id = selected_item.get("id")

    while remaining and len(selected_recommendations) < 3:

        best_candidate = None
        best_selection_score = -1

        for candidate in remaining:

            diversity_score = calculate_diversity(
                candidate["items"],
                [
                    result["items"]
                    for result in selected_recommendations
                ],
                selected_id
            )

            # A small diversity bonus prevents nearly
            # identical outfits from dominating all results.
            selection_score = (
                candidate["final_score"] * 0.90 +
                diversity_score * 0.10
            )

            if selection_score > best_selection_score:

                best_selection_score = selection_score

                best_candidate = candidate

        if best_candidate is None:
            break

        selected_recommendations.append(
            best_candidate
        )

        remaining.remove(
            best_candidate
        )

    return selected_recommendations
