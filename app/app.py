import os
import sys

import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download


st.set_page_config(
    page_title="Closet Genius | Your Personal Stylist",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(APP_DIR, "assets")

LOGO_PATH = os.path.join(ASSETS_DIR, "closet_genius_logo_concept.png")
HERO_IMAGE_PATH = os.path.join(ASSETS_DIR, "closet_genius_hero_photo_concept.jpg")

MODEL_REPO_ID = "Elaria-Shenoda18/closet-genius-model"
MODEL_FILENAME = "closet_genius_model.keras"

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db import initialize_db, get_all_items_as_dicts
from model.recommendations import OCCASIONS, get_top_recommendations
from wardrobe import add_wardrobe_item, delete_wardrobe_item


@st.cache_resource(show_spinner=False)
def load_trained_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model",
    )
    return tf.keras.models.load_model(model_path, compile=False)


try:
    with st.spinner("Preparing your personal AI stylist..."):
        model = load_trained_model()
except Exception as error:
    st.error("Closet Genius could not load its trained AI model.")
    st.exception(error)
    st.stop()


try:
    initialize_db()
except Exception as error:
    st.error("Closet Genius could not initialize the wardrobe database.")
    st.exception(error)
    st.stop()


def load_wardrobe():
    return get_all_items_as_dicts()


# ---------------------------------------------------------
# DESIGN SYSTEM
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    :root {
        --cg-cream: #F8F5EF;
        --cg-paper: #FFFEFB;
        --cg-sidebar: #F0EAE0;
        --cg-ink: #303832;
        --cg-muted: #777B73;
        --cg-sage: #7D8D7B;
        --cg-sage-dark: #657663;
        --cg-sage-pale: #E9EFE7;
        --cg-border: #E7DED2;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'DM Sans', 'Aptos', 'Segoe UI', sans-serif !important;
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--cg-cream);
        color: var(--cg-ink);
    }

    [data-testid="stHeader"] { background: rgba(248,245,239,.94); }

    .block-container {
        max-width: 1280px;
        padding-top: 3.6rem;
        padding-bottom: 4rem;
    }

    .hero-eyebrow {
        display: inline-block;
        margin: 0 0 1.05rem 0;
        padding: 8px 15px;
        border-radius: 999px;
        background: #F2E3D9;
        color: #A66F59;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .13em;
        line-height: 1.5;
        text-transform: uppercase;
    }

    h1, h2, h3,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {
        font-family: 'Playfair Display', Georgia, serif !important;
        color: var(--cg-ink) !important;
        letter-spacing: -.35px;
        line-height: 1.2;
    }

    h1 { font-size: clamp(2.15rem, 4vw, 3.15rem) !important; font-weight: 600 !important; }
    h2 { font-size: clamp(1.65rem, 3vw, 2.15rem) !important; font-weight: 600 !important; }
    h3 { font-size: 1.28rem !important; font-weight: 600 !important; }

    p, li, label, input, textarea, button,
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] {
        font-family: 'DM Sans', 'Aptos', 'Segoe UI', sans-serif !important;
    }

    p, li { color: #626A62; line-height: 1.7; font-size: .98rem; }
    [data-testid="stCaptionContainer"] p { color: var(--cg-muted); font-size: .83rem; }

    [data-testid="stSidebar"] {
        background: var(--cg-sidebar);
        border-right: 1px solid var(--cg-border);
    }

    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {
        color: var(--cg-ink) !important;
        font-weight: 500;
    }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        min-height: 54px;
        margin: 5px 0;
        border-radius: 15px;
        text-align: left;
        padding-left: 18px;
        font-size: .98rem;
        font-weight: 700;
        box-shadow: 0 3px 10px rgba(76,87,73,.07);
    }

    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background: #FFFCF7;
        color: #536354;
        border: 1px solid #DCDCCF;
    }

    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background: #E8EFE6;
        color: #405441;
        border-color: #A9B9A5;
    }

    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(115deg, #829681, #667E69);
        color: #FFF;
        border: 1px solid #718771;
        box-shadow: 0 5px 14px rgba(91,117,94,.20);
    }

    .stButton > button {
        min-height: 45px;
        border: 1px solid var(--cg-sage);
        border-radius: 12px;
        background: var(--cg-sage);
        color: #FFF;
        font-size: .96rem;
        font-weight: 700;
    }

    .stButton > button:hover {
        background: var(--cg-sage-dark);
        border-color: var(--cg-sage-dark);
        color: #FFF;
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background: var(--cg-paper);
        border-color: #DCD2C5;
        border-radius: 11px;
    }

    [data-testid="stFileUploader"] {
        background: var(--cg-paper);
        border: 1.5px dashed #BDAE9C;
        border-radius: 16px;
        padding: 14px;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--cg-paper);
        border: 1px solid var(--cg-border) !important;
        border-radius: 18px !important;
        padding: 10px;
    }

    [data-testid="stImage"] img {
        border-radius: 13px;
        object-fit: contain;
    }

    [data-testid="stMetric"] {
        background: var(--cg-sage-pale);
        padding: 14px 16px;
        border: 1px solid #DCE5D9;
        border-radius: 14px;
    }

    [data-testid="stMetricLabel"] { color: #667568 !important; }
    [data-testid="stMetricValue"] { color: #526B59 !important; }
    [data-testid="stAlert"] { border-radius: 13px; }
    hr { border-color: var(--cg-border); }
    footer { visibility: hidden; }

    @media (max-width: 768px) {
        .block-container { padding: 1rem 1rem 3rem 1rem; }
        h1 { font-size: 2.1rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def page_hero(label, title, description):
    text_col, image_col = st.columns([1.45, 1], vertical_alignment="center")

    with text_col:
        st.markdown(
            f'<div class="hero-eyebrow">✦ &nbsp; {label}</div>',
            unsafe_allow_html=True,
        )
        st.title(title)
        st.write(description)

    with image_col:
        if os.path.isfile(HERO_IMAGE_PATH):
            st.image(HERO_IMAGE_PATH, use_container_width=True)


def section_title(title):
    st.subheader(title)


def show_item_image(image_path, caption=None, width=None):
    if image_path and os.path.isfile(image_path):
        st.image(
            image_path,
            caption=caption,
            use_container_width=(width is None),
            width=width,
        )
    else:
        st.warning("The image file for this clothing item could not be found.")


def show_color_details(item):
    st.write(f"**Dominant color:** {item.get('dominant_color') or 'Unknown'}")
    st.write(f"**Color HEX:** {item.get('color_hex') or 'N/A'}")


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

with st.sidebar:
    if os.path.isfile(LOGO_PATH):
        st.image(LOGO_PATH, width=180)
    else:
        st.title("Closet Genius")

    st.caption("YOUR PERSONAL STYLE ASSISTANT")
    st.markdown("---")
    st.markdown("**EXPLORE YOUR CLOSET**")

    if "main_navigation" not in st.session_state:
        st.session_state["main_navigation"] = "My Wardrobe"

    navigation_pages = [
        "My Wardrobe",
        "Create an Outfit",
        "Your Recommendations",
    ]

    for page_name in navigation_pages:
        active = st.session_state["main_navigation"] == page_name
        if st.button(
            page_name,
            key=f"nav_{page_name.lower().replace(' ', '_')}",
            type="primary" if active else "secondary",
            use_container_width=True,
        ):
            st.session_state["main_navigation"] = page_name
            st.rerun()

    page = st.session_state["main_navigation"]
    st.markdown("---")
    st.caption("Your wardrobe. Your style. Your choice.")


# ---------------------------------------------------------
# ONE-TIME STATUS MESSAGES
# ---------------------------------------------------------

flash_message = st.session_state.pop("cg_flash_message", None)
flash_type = st.session_state.pop("cg_flash_type", "success")

if flash_message:
    if flash_type == "error":
        st.error(flash_message)
    elif flash_type == "warning":
        st.warning(flash_message)
    else:
        st.success(flash_message)


# =========================================================
# MY WARDROBE
# =========================================================

if page == "My Wardrobe":

    page_hero(
        "Your personal collection",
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
                    "Your AI stylist will identify the clothing category "
                    "and dominant color."
                )

                if st.button(
                    "Add to My Wardrobe",
                    use_container_width=True,
                    key="add_wardrobe_item_button",
                ):
                    try:
                        with st.spinner("Analyzing your clothing item..."):
                            added_item = add_wardrobe_item(uploaded_image, model)

                        st.session_state["cg_flash_message"] = (
                            f"Item added successfully! "
                            f"Category: {added_item['category']} | "
                            f"Color: {added_item['dominant_color']} | "
                            f"Item ID: {added_item['id']}"
                        )
                        st.session_state["cg_flash_type"] = "success"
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

                    if st.button(
                        "Delete Item",
                        key=f"delete_wardrobe_item_{item['id']}",
                        use_container_width=True,
                        type="secondary",
                    ):
                        try:
                            deleted = delete_wardrobe_item(item["id"])
                            if deleted:
                                st.session_state["cg_flash_message"] = (
                                    f"Item ID {item['id']} was deleted from your wardrobe."
                                )
                                st.session_state["cg_flash_type"] = "success"
                            else:
                                st.session_state["cg_flash_message"] = (
                                    f"Item ID {item['id']} was not found."
                                )
                                st.session_state["cg_flash_type"] = "warning"

                            # Clear recommendations that may contain the deleted item.
                            st.session_state.pop("recommendations", None)
                            st.rerun()

                        except Exception as error:
                            st.error(f"Could not delete this item: {error}")


# =========================================================
# CREATE AN OUTFIT
# =========================================================

elif page == "Create an Outfit":

    page_hero(
        "Style something beautiful",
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

        item_options = {
            (
                f"{item.get('category', 'Unknown')} — "
                f"{item.get('dominant_color') or 'Unknown'} "
                f"(ID: {item.get('id')})"
            ): item.get("id")
            for item in wardrobe_items
        }

        option_labels = list(item_options.keys())

        # If a previously selected item was deleted, fall back to first item.
        current_id = st.session_state.get("selected_wardrobe_item_id")
        valid_ids = set(item_options.values())
        if current_id not in valid_ids:
            current_id = wardrobe_items[0]["id"]

        default_index = next(
            (
                i for i, label in enumerate(option_labels)
                if item_options[label] == current_id
            ),
            0,
        )

        select_col, preview_col = st.columns([1.35, 1])

        with select_col:
            selected_item_label = st.selectbox(
                "Select one clothing item",
                options=option_labels,
                index=default_index,
                key="selected_wardrobe_item",
            )

        selected_item_id = item_options[selected_item_label]
        st.session_state["selected_wardrobe_item_id"] = selected_item_id

        selected_item = next(
            item for item in wardrobe_items
            if item.get("id") == selected_item_id
        )

        with preview_col:
            image_path = selected_item.get("image_path")
            if image_path and os.path.isfile(image_path):
                st.image(
                    image_path,
                    caption=(
                        f"{selected_item.get('category', 'Item')} — "
                        f"{selected_item.get('dominant_color') or 'Unknown'}"
                    ),
                    width=190,
                )
            else:
                st.info("No preview available for this item.")

        with st.container(border=True):
            st.markdown("### Your selected piece")
            st.write(f"**Category:** {selected_item.get('category', 'Unknown')}")
            show_color_details(selected_item)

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
                    st.session_state["cg_flash_message"] = (
                        f"{len(recommendations)} distinct outfit "
                        f"recommendation(s) are ready!"
                    )
                    st.session_state["cg_flash_type"] = "success"
                    st.session_state["main_navigation"] = "Your Recommendations"
                    st.rerun()
                else:
                    st.warning(
                        "There are not enough items in the required clothing "
                        "categories to create an outfit. Add the missing "
                        "categories to your wardrobe and try again."
                    )

            except Exception as error:
                st.error(f"Could not create outfit recommendations: {error}")


# =========================================================
# YOUR RECOMMENDATIONS
# =========================================================

elif page == "Your Recommendations":

    page_hero(
        "Made for your style",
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
                f"{len(recommendations)} distinct outfit recommendation(s) "
                "generated from your wardrobe."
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
                                    item.get("dominant_color") or "Unknown"
                                )
                                st.write(
                                    f"Color HEX: {item.get('color_hex') or 'N/A'}"
                                )
                    else:
                        st.warning(
                            "No clothing items were returned for this look."
                        )
