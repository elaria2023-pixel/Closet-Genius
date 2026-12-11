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
        background-color: #F8F3EA;
        color: #343B46;
        font-family: 'Segoe UI', sans-serif;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #F8F3EA;
    }

    [data-testid="stHeader"] {
        background: rgba(248, 243, 234, 0.95);
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
    }

    [data-testid="stSidebar"] {
        background-color: #F0E8DC;
        border-right: 1px solid #E6DCCE;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.8rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] label {
        color: #343B46 !important;
    }

    h1, h2, h3 {
        color: #343B46 !important;
        letter-spacing: -0.4px;
    }

    p, label, li {
        color: #666B68;
    }

    .stButton > button {
        background-color: #788579;
        color: white;
        border: none;
        border-radius: 12px;
        min-height: 45px;
        font-weight: 650;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #657567;
        color: white;
        border: none;
        transform: translateY(-1px);
    }

    [data-testid="stFileUploader"] {
        background-color: #FFFCF7;
        border: 1.5px dashed #B9AA98;
        border-radius: 16px;
        padding: 14px;
    }

    [data-baseweb="select"] > div {
        background-color: #FFFCF7;
        border-color: #DED4C8;
        border-radius: 11px;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFCF7;
        border: 1px solid #E9E0D5 !important;
        border-radius: 18px !important;
        padding: 8px;
    }

    [data-testid="stImage"] img {
        border-radius: 13px;
        object-fit: contain;
    }

    [data-testid="stMetric"] {
        background-color: #E9EFE7;
        padding: 14px;
        border-radius: 14px;
        border: 1px solid #DCE5D9;
    }

    [data-testid="stMetricLabel"] {
        color: #667568 !important;
    }

    [data-testid="stMetricValue"] {
        color: #526B59 !important;
        font-weight: 750;
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
    }

    hr {
        border-color: #E6DCCE;
    }

    footer {
        visibility: hidden;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 7. REUSABLE PAGE ELEMENTS
# =========================================================

def page_hero(label, title, description):
    """
    Display the page introduction using native Streamlit elements.
    No HTML or code snippets are rendered in the hero section.
    """
    text_col, image_col = st.columns([1.5, 1], vertical_alignment="center")

    with text_col:
        with st.container(border=True):
            st.caption(label.upper())
            st.title(title)
            st.write(description)

    with image_col:
        if os.path.isfile(HERO_IMAGE_PATH):
            st.image(HERO_IMAGE_PATH, use_container_width=True)


def section_title(title):
    st.subheader(title)


def show_item_image(image_path, caption=None):
    """Display an item image if its saved file is available."""
    if image_path and os.path.isfile(image_path):
        st.image(
            image_path,
            caption=caption,
            use_container_width=True,
        )
    else:
        st.warning("The image file for this item could not be found.")


def show_color_details(item):
    """Show the detected color without rendering it as a code block."""
    st.write(f"**Dominant color:** {item.get('dominant_color', 'Unknown')}")
    st.write(f"**Color HEX:** {item.get('color_hex', 'N/A')}")


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    if os.path.isfile(LOGO_PATH):
        st.image(LOGO_PATH, width=180)
    else:
        st.title("Closet Genius")

    st.caption("YOUR PERSONAL STYLE ASSISTANT")
    st.markdown("---")

    page = st.radio(
        "EXPLORE",
        [
            "My Wardrobe",
            "Create an Outfit",
            "Your Recommendations",
        ],
        key="main_navigation",
    )

    st.markdown("---")
    st.caption("Your wardrobe. Your style. Your choice.")


# =========================================================
# 9. MY WARDROBE PAGE
# =========================================================

if page == "My Wardrobe":

    page_hero(
        "YOUR PERSONAL COLLECTION",
        "My Wardrobe",
        "All your favorite clothing pieces, beautifully organized in one place.",
    )

    section_title("Add a New Clothing Item")

    uploaded_image = st.file_uploader(
        "Upload a clothing item image",
        type=["jpg", "jpeg", "png"],
        help="Upload one clothing item. A background-removed image is recommended.",
        key="wardrobe_image_uploader",
    )

    if uploaded_image is not None:
        with st.container(border=True):
            preview_col, details_col = st.columns([1, 2])

            with preview_col:
                st.image(
                    uploaded_image,
                    caption="Your clothing item",
                    use_container_width=True,
                )

            with details_col:
                st.markdown("### Ready to add?")
                st.write(
                    "Your AI stylist will identify the clothing "
                    "category and dominant color."
                )

                if st.button(
                    "Add to My Wardrobe",
                    use_container_width=True,
                    key="add_wardrobe_item_button",
                ):
                    try:
                        with st.spinner("Analyzing your clothing item..."):
                            add_wardrobe_item(uploaded_image, model)

                        st.success("Your item has been added successfully!")
                        st.rerun()

                    except Exception as error:
                        st.error(f"Could not add this item: {error}")

    st.markdown("---")
    section_title("Your Clothing Collection")

    try:
        wardrobe_items = load_wardrobe()
    except Exception as error:
        st.error(f"Could not load your wardrobe: {error}")
        wardrobe_items = []

    if not wardrobe_items:
        with st.container(border=True):
            st.markdown("### Your wardrobe is waiting!")
            st.write("Add your first clothing item to get started.")
    else:
        st.caption(f"{len(wardrobe_items)} clothing items in your wardrobe")

        columns = st.columns(4)

        for index, item in enumerate(wardrobe_items):
            with columns[index % 4]:
                with st.container(border=True):
                    show_item_image(item.get("image_path"))
                    st.markdown(f"### {item.get('category', 'Unknown')}")
                    st.caption(f"Item ID: {item.get('id', 'N/A')}")
                    show_color_details(item)


# =========================================================
# 10. CREATE AN OUTFIT PAGE
# =========================================================

elif page == "Create an Outfit":

    page_hero(
        "STYLE SOMETHING BEAUTIFUL",
        "Create an Outfit",
        "Choose one piece from your wardrobe and let your AI stylist find the perfect combination.",
    )

    try:
        wardrobe_items = load_wardrobe()
    except Exception as error:
        st.error(f"Could not load your wardrobe: {error}")
        wardrobe_items = []

    if not wardrobe_items:
        st.warning("Your wardrobe is empty. Add clothing items first.")

    else:
        section_title("01 — Choose Your Clothing Item")

        # Include the ID in the label so items with identical names remain distinct.
        item_options = {
            (
                f"{item.get('category', 'Unknown')} - "
                f"{item.get('dominant_color', 'Unknown')} "
                f"(ID: {item.get('id')})"
            ): item.get("id")
            for item in wardrobe_items
        }

        selected_item_label = st.selectbox(
            "Select one clothing item",
            options=list(item_options.keys()),
            key="selected_wardrobe_item",
        )

        selected_item_id = item_options[selected_item_label]

        selected_item = next(
            item
            for item in wardrobe_items
            if item.get("id") == selected_item_id
        )

        with st.container(border=True):
            image_col, info_col = st.columns([1, 2])

            with image_col:
                show_item_image(selected_item.get("image_path"))

            with info_col:
                st.markdown("### Your selected piece")
                st.write(f"**Category:** {selected_item.get('category', 'Unknown')}")
                show_color_details(selected_item)

        st.markdown("")
        section_title("02 — Choose Your Occasion")

        selected_occasion = st.selectbox(
            "Where are you going?",
            options=OCCASIONS,
            key="selected_occasion",
        )

        if st.button(
            "Create My Outfits",
            use_container_width=True,
            key="create_outfits_button",
        ):
            try:
                with st.spinner(
                    "Your AI stylist is creating outfit combinations..."
                ):
                    recommendations = get_top_recommendations(
                        wardrobe_items,
                        selected_item,
                        selected_occasion,
                    )

                st.session_state["recommendations"] = recommendations
                st.session_state["selected_item_id"] = selected_item_id
                st.session_state["selected_occasion_result"] = selected_occasion

                if recommendations:
                    st.success("Your outfit recommendations are ready!")
                    st.info("Open Your Recommendations to see your outfits.")
                else:
                    st.warning(
                        "There are not enough items in the required clothing "
                        "categories to create an outfit. Add the missing "
                        "categories to your wardrobe and try again."
                    )

            except Exception as error:
                st.error(f"Could not create outfit recommendations: {error}")


# =========================================================
# 11. YOUR RECOMMENDATIONS PAGE
# =========================================================

elif page == "Your Recommendations":

    page_hero(
        "MADE FOR YOUR STYLE",
        "Your Recommendations",
        "Your best outfit combinations, selected from your own wardrobe.",
    )

    if "recommendations" not in st.session_state:
        st.info(
            "Your recommendations will appear here. "
            "Start by creating an outfit."
        )

    else:
        recommendations = st.session_state.get("recommendations", [])
        selected_occasion = st.session_state.get(
            "selected_occasion_result",
            "Not specified",
        )

        st.write(f"**Occasion:** {selected_occasion}")

        if not recommendations:
            st.warning(
                "Not enough wardrobe items are available to create an outfit. "
                "Return to My Wardrobe and add the missing clothing categories."
            )

        else:
            section_title("Your Outfit Combinations")
            st.caption(
                f"{len(recommendations)} outfit recommendation(s) generated "
                "from your wardrobe."
            )

            for index, recommendation in enumerate(recommendations, start=1):
                score = float(recommendation.get("final_score", 0)) * 100
                outfit_items = recommendation.get("items", [])

                with st.container(border=True):
                    header_col, score_col = st.columns([3, 1])

                    with header_col:
                        st.markdown(f"### Look {index:02d}")
                        st.caption("PERSONALIZED OUTFIT COMBINATION")

                    with score_col:
                        st.metric(
                            label="Style Match",
                            value=f"{score:.2f}%",
                        )

                    if outfit_items:
                        item_columns = st.columns(len(outfit_items))

                        for item_column, item in zip(item_columns, outfit_items):
                            with item_column:
                                show_item_image(item.get("image_path"))
                                st.markdown(
                                    f"**{item.get('category', 'Unknown')}**"
                                )
                                st.caption(
                                    item.get("dominant_color", "Unknown")
                                )
                                st.write(
                                    f"Color HEX: {item.get('color_hex', 'N/A')}"
                                )
                    else:
                        st.warning("No clothing items were returned for this look.")
