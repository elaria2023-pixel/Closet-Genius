import os
import uuid
from PIL import Image

from model.predict import predict_category
from model.color_analysis import extract_dominant_color
from database.db import add_item, delete_item


APP_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(APP_DIR, "wardrobe_images")
os.makedirs(IMAGE_DIR, exist_ok=True)


def add_wardrobe_item(image, model):
    """Analyze and save one uploaded clothing item."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)

    rgba_image = image.convert("RGBA")
    image_filename = f"{uuid.uuid4().hex}.png"
    image_path = os.path.join(IMAGE_DIR, image_filename)

    try:
        rgba_image.save(image_path, format="PNG")

        rgb_image = Image.new("RGB", rgba_image.size, (255, 255, 255))
        rgb_image.paste(
            rgba_image,
            mask=rgba_image.getchannel("A")
        )

        category, confidence = predict_category(model, rgb_image)
        dominant_color, color_hex = extract_dominant_color(rgba_image)

        item_id = add_item(
            image_path=image_path,
            category=category,
            dominant_color=dominant_color,
            color_hex=color_hex
        )

        return {
            "id": item_id,
            "image_path": image_path,
            "category": category,
            "confidence": confidence,
            "dominant_color": dominant_color,
            "color_hex": color_hex
        }

    except Exception:
        if os.path.exists(image_path):
            os.remove(image_path)
        raise


def delete_wardrobe_item(item_id):
    """
    Delete the database record and its image.
    Only files inside this app's wardrobe_images directory are removed.
    """
    image_path = delete_item(item_id)

    if not image_path:
        return False

    safe_image_dir = os.path.realpath(IMAGE_DIR)
    actual_image_path = os.path.realpath(image_path)

    if (
        os.path.commonpath([safe_image_dir, actual_image_path]) == safe_image_dir
        and os.path.isfile(actual_image_path)
    ):
        os.remove(actual_image_path)

    return True
