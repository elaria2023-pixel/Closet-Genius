
import os
import numpy as np
import tensorflow as tf

from model.preprocess import preprocess_image

LABELS = [
    "Bags",
    "Bottomwear",
    "Dress",
    "Shoes",
    "Topwear"
]


def load_model(model_path):
    """
    Load the trained Closet Genius model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = tf.keras.models.load_model(model_path)

    return model


def predict_category(model, image):
    """
    Predict the clothing category from an uploaded image.

    Returns:
        category: Predicted clothing category.
        confidence: Prediction confidence.
    """

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    predicted_index = int(np.argmax(predictions[0]))

    category = LABELS[predicted_index]

    confidence = float(predictions[0][predicted_index])

    return category, confidence
