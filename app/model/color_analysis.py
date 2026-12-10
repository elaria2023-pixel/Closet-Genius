
import numpy as np
import colour
import matplotlib.colors as mcolors

from PIL import Image
from sklearn.cluster import KMeans


def rgb_to_lab(rgb):
    rgb = np.array(rgb, dtype=float) / 255.0
    xyz = colour.sRGB_to_XYZ(rgb)
    return colour.XYZ_to_Lab(xyz)


# Prepare XKCD color reference
XKCD_REFERENCE = []

for name, hex_code in mcolors.XKCD_COLORS.items():

    rgb = tuple(
        round(value * 255)
        for value in mcolors.to_rgb(hex_code)
    )

    XKCD_REFERENCE.append({
        "name": name.replace("xkcd:", "").title(),
        "hex": hex_code.upper(),
        "lab": rgb_to_lab(rgb)
    })


def get_color_name(rgb):

    target_lab = rgb_to_lab(rgb)

    distances = []

    for color in XKCD_REFERENCE:

        distance = colour.delta_E(
            target_lab,
            color["lab"],
            method="CIE 2000"
        )

        distances.append((
            float(distance),
            color["name"]
        ))

    distances.sort(key=lambda x: x[0])

    return distances[0][1]


def extract_dominant_color(image):

    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGBA")
    image.thumbnail((300, 300))

    pixels = np.array(image)

    rgb_pixels = pixels[:, :, :3].reshape(-1, 3)
    alpha_pixels = pixels[:, :, 3].reshape(-1)

    # Exclude transparent pixels
    visible_pixels = rgb_pixels[alpha_pixels > 128]

    if len(visible_pixels) == 0:
        raise ValueError("The image contains no visible pixels.")

    # Sample pixels if necessary
    if len(visible_pixels) > 10000:

        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(visible_pixels),
            10000,
            replace=False
        )

        sample = visible_pixels[indices]

    else:
        sample = visible_pixels

    # Cluster visible colors
    n_clusters = min(3, len(np.unique(sample, axis=0)))

    if n_clusters == 0:
        raise ValueError("No valid colors found.")

    if n_clusters == 1:
        dominant_rgb = sample[0].astype(int)

    else:

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(sample)

        counts = np.bincount(labels)

        dominant_rgb = np.round(
            kmeans.cluster_centers_[np.argmax(counts)]
        ).astype(int)

    rgb = tuple(int(value) for value in dominant_rgb)

    color_name = get_color_name(rgb)

    color_hex = "#{:02X}{:02X}{:02X}".format(*rgb)

    return color_name, color_hex
