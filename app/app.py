
import os
import sys

import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Closet Genius | Your Personal Stylist",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. PROJECT PATHS AND MODEL SETTINGS
# =========================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

ASSETS_DIR = os.path.join(APP_DIR, "assets")
LOGO_PATH = os.path.join(ASSETS_DIR, "closet_genius_logo_concept.png")
HERO_IMAGE_PATH = os.path.join(ASSETS_DIR, "closet_genius_hero_photo_concept.jpg")

MODEL_REPO_ID = "Elaria-Shenoda18/closet-genius-model"
MODEL_FILENAME = "closet_genius_model.keras"

# Make the app folder available for local project imports.
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)


# =========================================================
# 3. PROJECT IMPORTS
# =========================================================

from database.db import initialize_db, get_all_items_as_dicts
from model.recommendations import OCCASIONS, get_top_recommendations
from wardrobe import add_wardrobe_item


# =========================================================
# 4. LOAD THE TRAINED MODEL
# =========================================================

@st.cache_resource
def load_trained_model():
    """Download the trained model from Hugging Face and cache it."""
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model",
    )
    return tf.keras.models.load_model(model_path)


try:
    with st.spinner("Preparing your personal AI stylist..."):
        model = load_trained_model()
except Exception as error:
    st.error("Unable to load the Closet Genius AI model.")
    st.exception(error)
    st.stop()


# =========================================================
# 5. INITIALIZE THE DATABASE
# =========================================================

try:
    initialize_db()
except Exception as error:
    st.error("Unable to initialize the wardrobe database.")
    st.exception(error)
    st.stop()


def load_wardrobe():
    """Return all saved wardrobe items as dictionaries."""
    return get_all_items_as_dicts()


# =========================================================
# 6. CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
