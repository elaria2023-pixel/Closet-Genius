
import os
import uuid
from PIL import Image

from model.predict import predict_category
from model.color_analysis import extract_dominant_color
from database import add_item


APP_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIR = os.path.join(APP_DIR, "wardrobe_images")
os.makedirs(IMAGE_DIR, exist_ok=True)


def add_wardrobe_item(image, model):
    """
    Process and save one uploaded clothing item.
    Preserves transparent PNG backgrounds.
    """

    if not isinstance(image, Image.Image):
        image = Image.open(image)

    # Preserve image transparency
    rgba_image = image.convert("RGBA")

    # Generate unique PNG filename
    image_filename = f"{uuid.uuid4().hex}.png"
    image_path = os.path.join(IMAGE_DIR, image_filename)

    try:
        # Save image with transparency
        rgba_image.save(image_path, format="PNG")

        # Create RGB copy for MobileNetV2
        rgb_image = Image.new("RGB", rgba_image.size, (255, 255, 255))
        rgb_image.paste(
            rgba_image,
            mask=rgba_image.getchannel("A")
        )

        # Predict clothing category
        category, confidence = predict_category(
            model,
            rgb_image
        )

        # Extract dominant color
        dominant_color, color_hex = extract_dominant_color(
            rgba_image
        )

        # Save item information in database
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
