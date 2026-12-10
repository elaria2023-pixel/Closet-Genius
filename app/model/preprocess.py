
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224


def preprocess_image(image):
    """
    Prepare an uploaded clothing image for MobileNetV2.

    Args:
        image: PIL Image or image bytes.

    Returns:
        Preprocessed image with shape (1, 224, 224, 3).
    """

    # Convert image to RGB
    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGB")

    # Convert PIL image to NumPy array
    image_array = np.array(image)

    # Resize image
    image_tensor = tf.convert_to_tensor(image_array)
    image_tensor = tf.image.resize(
        image_tensor,
        [IMG_SIZE, IMG_SIZE]
    )

    # Apply MobileNetV2 preprocessing
    image_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_tensor
    )

    # Add batch dimension
    image_tensor = tf.expand_dims(image_tensor, axis=0)

    return image_tensor
