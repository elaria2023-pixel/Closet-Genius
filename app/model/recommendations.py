
from itertools import product

import numpy as np
import colour
import matplotlib.colors as mcolors


# Available occasions
OCCASIONS = [
    "Casual",
    "Work",
    "Formal",
    "Party",
    "Sport"
]


# Occasion color preferences
OCCASION_COLORS = {
    "Casual": [
        "White", "Black", "Blue", "Gray",
        "Beige", "Brown", "Green"
    ],

    "Work": [
        "Black", "White", "Gray",
        "Dark Gray", "Beige", "Blue", "Brown"
    ],

    "Formal": [
        "Black", "White", "Gray",
        "Dark Gray", "Beige", "Navy", "Brown"
    ],

    "Party": [
        "Black", "Red", "Pink", "Purple",
        "Blue", "White", "Gold"
    ],

    "Sport": [
        "Black", "White", "Blue",
        "Gray", "Red", "Green"
    ]
}


# Occasion suitability weights for clothing categories
OCCASION_CATEGORY_WEIGHTS = {
    "Casual": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.8,
        "Dress": 1.0
    },

    "Work": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.9,
        "Dress": 1.0
    },

    "Formal": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.9,
        "Dress": 1.0
    },

    "Party": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.9,
        "Dress": 1.0
    },

    "Sport": {
        "Topwear": 1.0,
        "Bottomwear": 1.0,
        "Shoes": 1.0,
        "Bags": 0.7,
        "Dress": 0.3
    }
}


# Convert RGB values to CIE Lab
def rgb_to_lab(rgb):

    rgb = np.array(rgb, dtype=float) / 255.0

    xyz = colour.sRGB_to_XYZ(rgb)

    return colour.XYZ_to_Lab(xyz)


# Convert HEX color to RGB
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


# Calculate CIEDE2000 color difference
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


# Detect neutral colors using Lab chroma
def is_neutral_color(rgb):

    lab = rgb_to_lab(rgb)

    chroma = np.sqrt(
        lab[1] ** 2 + lab[2] ** 2
    )

    return chroma < 18


# Convert occasion color names into RGB references
def get_occasion_reference_colors(occasion):

    reference_colors = []

    for color_name in OCCASION_COLORS[occasion]:

        try:
            rgb = mcolors.to_rgb(
                color_name.replace(" ", "")
            )

            rgb = tuple(
                round(value * 255)
                for value in rgb
            )

            reference_colors.append(rgb)

        except ValueError:
            continue

    return reference_colors


# Calculate color compatibility between outfit items
def calculate_color_compatibility(colors, occasion):

    if len(colors) < 2:
        return 1.0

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

    # Pairwise color harmony
    pair_scores = []

    for i in range(len(valid_colors)):

        for j in range(i + 1, len(valid_colors)):

            color1 = valid_colors[i]
            color2 = valid_colors[j]

            if (
                is_neutral_color(color1)
                or is_neutral_color(color2)
            ):

                score = 0.95

            else:

                delta_e = calculate_delta_e(
                    color1,
                    color2
                )

                score = np.exp(-delta_e / 35.0)

            pair_scores.append(float(score))

    harmony_score = sum(pair_scores) / len(pair_scores)

    # Occasion color preference
    reference_colors = get_occasion_reference_colors(
        occasion
    )

    occasion_scores = []

    for item_color in valid_colors:

        distances = [
            calculate_delta_e(
                item_color,
                reference_color
            )
            for reference_color in reference_colors
        ]

        if distances:

            best_distance = min(distances)

            score = np.exp(-best_distance / 45.0)

            occasion_scores.append(float(score))

    if occasion_scores:

        occasion_color_score = (
            sum(occasion_scores) / len(occasion_scores)
        )

    else:

        occasion_color_score = 0.5

    # Combine color harmony and occasion preferences
    final_color_score = (
        harmony_score * 0.75
        + occasion_color_score * 0.25
    )

    return float(final_color_score)


# Calculate occasion suitability
def calculate_occasion_suitability(items, occasion):

    if occasion not in OCCASIONS:
        raise ValueError(
            f"Unsupported occasion: {occasion}"
        )

    weights = OCCASION_CATEGORY_WEIGHTS[occasion]

    if not items:
        return 0.0

    scores = []

    for item in items:

        category = item["category"]

        score = weights.get(category, 0.5)

        scores.append(score)

    return sum(scores) / len(scores)


# Calculate final outfit score
def calculate_outfit_score(items, occasion):

    colors = [
        item.get("color_hex")
        for item in items
    ]

    color_score = calculate_color_compatibility(
        colors,
        occasion
    )

    occasion_score = calculate_occasion_suitability(
        items,
        occasion
    )

    final_score = (
        color_score * 0.60
        + occasion_score * 0.40
    )

    return {
        "color_score": color_score,
        "occasion_score": occasion_score,
        "final_score": final_score
    }


# Get required categories for the selected item
def get_required_categories(selected_category):

    outfit_rules = {
        "Topwear": ["Bottomwear", "Shoes", "Bags"],
        "Bottomwear": ["Topwear", "Shoes", "Bags"],
        "Shoes": ["Topwear", "Bottomwear", "Bags"],
        "Bags": ["Topwear", "Bottomwear", "Shoes"],
        "Dress": ["Shoes", "Bags"]
    }

    if selected_category not in outfit_rules:

        raise ValueError(
            f"Unsupported category: {selected_category}"
        )

    return outfit_rules[selected_category]


# Generate all possible outfit combinations
def generate_outfit_combinations(
    wardrobe_items,
    selected_item
):

    required_categories = get_required_categories(
        selected_item["category"]
    )

    category_options = []

    for category in required_categories:

        available_items = [
            item for item in wardrobe_items
            if item["category"] == category
            and item["id"] != selected_item["id"]
        ]

        if not available_items:
            return []

        category_options.append(available_items)

    combinations = []

    for combination in product(*category_options):

        outfit = [selected_item] + list(combination)

        combinations.append(outfit)

    return combinations


# Generate and return the top 3 recommendations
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

    recommendations = []

    for outfit in combinations:

        scores = calculate_outfit_score(
            outfit,
            occasion
        )

        recommendations.append({
            "items": outfit,
            "color_score": scores["color_score"],
            "occasion_score": scores["occasion_score"],
            "final_score": scores["final_score"]
        })

    recommendations.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    return recommendations[:3]
