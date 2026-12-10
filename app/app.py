
import os
import sys
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Closet Genius | Your Personal Stylist",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

WARDROBE_DIR = os.path.join(
    APP_DIR,
    "wardrobe_images"
)

ASSETS_DIR = os.path.join(
    APP_DIR,
    "assets"
)

LOGO_PATH = os.path.join(
    ASSETS_DIR,
    "closet_genius_logo_concept.png"
)

HERO_IMAGE_PATH = os.path.join(
    ASSETS_DIR,
    "closet_genius_hero_photo_concept.jpg"
)

MODEL_REPO_ID = "Elaria-Shenoda18/closet-genius-model"
MODEL_FILENAME = "closet_genius_model.keras"

sys.path.insert(0, APP_DIR)

# ==========================================
# 3. IMPORT PROJECT MODULES
# ==========================================

from database.db import (
    initialize_db,
    get_all_items_as_dicts
)

from model.predict import predict_category

from model.recommendations import (
    OCCASIONS,
    get_top_recommendations
)

from wardrobe import add_wardrobe_item

# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_trained_model():

    print("Loading Closet Genius model...", flush=True)

    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model"
    )

    loaded_model = tf.keras.models.load_model(model_path)

    print("Model loaded successfully!", flush=True)

    return loaded_model


try:

    with st.spinner("Preparing your personal AI stylist..."):

        model = load_trained_model()

except Exception as error:

    st.error("Unable to load the AI model.")

    st.exception(error)

    st.stop()

# ==========================================
# 5. INITIALIZE DATABASE
# ==========================================

initialize_db()


def load_wardrobe():

    return get_all_items_as_dicts()


# ==========================================
# 6. CUSTOM CSS - VISUAL IDENTITY
# ==========================================

st.markdown("""
<style>

/* =====================================
   MAIN APPLICATION
===================================== */

.stApp {
    background-color: #F8F3EA;
    color: #343B46;
    font-family: 'Segoe UI', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #F8F3EA;
}

[data-testid="stHeader"] {
    background: rgba(248, 243, 234, 0.95);
}

[data-testid="stMain"] {
    background-color: #F8F3EA;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

/* =====================================
   SIDEBAR
===================================== */

[data-testid="stSidebar"] {
    background-color: #F0E8DC;
    border-right: 1px solid #E6DCCE;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

[data-testid="stSidebar"] h1 {
    color: #343B46;
    font-size: 1.6rem;
    font-weight: 750;
}

[data-testid="stSidebar"] p {
    color: #77766E;
}

[data-testid="stSidebar"] label {
    color: #343B46 !important;
    font-weight: 550;
}

/* =====================================
   TYPOGRAPHY
===================================== */

h1, h2, h3 {
    color: #343B46 !important;
    letter-spacing: -0.5px;
}

p, label, li {
    color: #666B68;
}

h1 {
    font-size: 2.5rem !important;
    font-weight: 750 !important;
}

h2 {
    font-weight: 700 !important;
}

h3 {
    font-weight: 650 !important;
}

/* =====================================
   HERO SECTION
===================================== */

.hero {
    background: linear-gradient(
        120deg,
        #F0E5D9,
        #E8EDE4
    );

    padding: 2.2rem 2.4rem;
    border-radius: 22px;
    margin-bottom: 1rem;
    border: 1px solid #E8DED1;

    display: flex;
    flex-direction: column;
    justify-content: center;
    min-height: 270px;
}

.hero-label {
    color: #788579;
    font-size: 0.78rem;
    font-weight: 750;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero-title {
    color: #343B46;
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.2;
    margin-bottom: 12px;
}

.hero-description {
    color: #73766F;
    font-size: 1rem;
    line-height: 1.7;
}

/* =====================================
   SECTION TITLES
===================================== */

.section-heading {
    color: #343B46;
    font-size: 1.35rem;
    font-weight: 750;
    margin-top: 1.5rem;
    margin-bottom: 1rem;
}

/* =====================================
   CARDS
===================================== */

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

/* =====================================
   BUTTONS
===================================== */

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
    transform: translateY(-2px);
}

/* =====================================
   FILE UPLOADER
===================================== */

[data-testid="stFileUploader"] {
    background-color: #FFFCF7;
    border: 1.5px dashed #B9AA98;
    border-radius: 16px;
    padding: 16px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* =====================================
   SELECT BOXES
===================================== */

[data-baseweb="select"] > div {
    background-color: #FFFCF7;
    border-color: #DED4C8;
    border-radius: 11px;
}

/* =====================================
   RADIO BUTTONS
===================================== */

[data-testid="stRadio"] label {
    color: #343B46 !important;
}

/* =====================================
   METRICS
===================================== */

[data-testid="stMetric"] {
    background-color: #E9EFE7;
    padding: 15px;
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

/* =====================================
   ALERTS
===================================== */

[data-testid="stAlert"] {
    border-radius: 13px;
}

/* =====================================
   DIVIDERS
===================================== */

hr {
    border-color: #E6DCCE;
}

/* =====================================
   RESPONSIVE DESIGN
===================================== */

@media (max-width: 768px) {

    .block-container {
        padding-top: 1.2rem;
    }

    .hero {
        padding: 1.5rem;
        min-height: 200px;
    }

    .hero-title {
        font-size: 1.8rem;
    }

    h1 {
        font-size: 2rem !important;
    }

}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 7. REUSABLE DESIGN ELEMENTS
# ==========================================

def page_hero(label, title, description):

    col1, col2 = st.columns(
        [1.5, 1],
        vertical_alignment="center"
    )

    with col1:

        st.markdown(f"""
        <div class="hero">
            <div class="hero-label">{label}</div>

            <div class="hero-title">
                {title}
            </div>

            <div class="hero-description">
                {description}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        if os.path.exists(HERO_IMAGE_PATH):

            st.image(
                HERO_IMAGE_PATH,
                use_container_width=True
            )

        else:

            st.info("Add the hero image to the assets folder.")


def section_title(title):

    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    if os.path.exists(LOGO_PATH):

        st.image(
            LOGO_PATH,
            width=180
        )

    else:

        st.title("Closet Genius")

    st.caption("YOUR PERSONAL STYLE ASSISTANT")

    st.markdown("---")

    page = st.radio(
        "EXPLORE",
        [
            "My Wardrobe",
            "Create an Outfit",
            "Your Recommendations"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.caption(
        "Your wardrobe. Your style. Your choice."
    )


# ==========================================
# 9. MY WARDROBE PAGE
# ==========================================

if page == "My Wardrobe":

    page_hero(
        "YOUR PERSONAL COLLECTION",
        "My Wardrobe",
        "All your favorite clothing pieces, beautifully organized in one place."
    )

    section_title("Add a New Clothing Item")

    uploaded_image = st.file_uploader(
        "Upload a clothing item image",
        type=["jpg", "jpeg", "png"],
        help="Upload an individual clothing item with its background removed."
    )

    if uploaded_image is not None:

        with st.container(border=True):

            col1, col2 = st.columns([1, 2])

            with col1:

                st.image(
                    uploaded_image,
                    caption="Your clothing item",
                    width="stretch"
                )

            with col2:

                st.markdown("### Ready to add?")

                st.write(
                    "Your AI stylist will identify the clothing "
                    "category and dominant color."
                )

                if st.button(
                    "Add to My Wardrobe",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Analyzing your clothing item..."
                        ):

                            add_wardrobe_item(
                                uploaded_image,
                                model
                            )

                        st.success(
                            "Your item has been added successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Could not add item: {error}"
                        )

    st.markdown("---")

    wardrobe_items = load_wardrobe()

    section_title("Your Clothing Collection")

    if not wardrobe_items:

        with st.container(border=True):

            st.markdown("""
            <div style="text-align:center; padding:25px;">
                <div style="font-size:48px;">🧥</div>
                <h3>Your wardrobe is waiting!</h3>
                <p>Add your first clothing item to get started.</p>
            </div>
            """, unsafe_allow_html=True)

    else:

        st.caption(
            f"{len(wardrobe_items)} clothing items in your wardrobe"
        )

        cols = st.columns(4)

        for index, item in enumerate(wardrobe_items):

            with cols[index % 4]:

                with st.container(border=True):

                    image_path = item["image_path"]

                    if os.path.exists(image_path):

                        st.image(
                            image_path,
                            width="stretch"
                        )

                    else:

                        st.warning("Image not found")

                    st.markdown(
                        f"### {item['category']}"
                    )

                    st.caption(
                        f"Item ID: {item['id']}"
                    )

                    st.write(
                        f"**{item['dominant_color']}**"
                    )

                    st.code(
                        item["color_hex"]
                    )


# ==========================================
# 10. CREATE AN OUTFIT PAGE
# ==========================================

elif page == "Create an Outfit":

    page_hero(
        "STYLE SOMETHING BEAUTIFUL",
        "Create an Outfit",
        "Choose one piece from your wardrobe and let your AI stylist find the perfect combination."
    )

    wardrobe_items = load_wardrobe()

    if not wardrobe_items:

        st.warning(
            "Your wardrobe is empty. Add clothing items first."
        )

    else:

        section_title(
            "01 — Choose Your Clothing Item"
        )

        item_options = {
            f"{item['category']} - {item['dominant_color']} "
            f"(ID: {item['id']})": item["id"]
            for item in wardrobe_items
        }

        selected_item_label = st.selectbox(
            "Select one clothing item",
            options=list(item_options.keys())
        )

        selected_item_id = item_options[
            selected_item_label
        ]

        selected_item = next(
            item for item in wardrobe_items
            if item["id"] == selected_item_id
        )

        with st.container(border=True):

            col1, col2 = st.columns([1, 2])

            with col1:

                if os.path.exists(
                    selected_item["image_path"]
                ):

                    st.image(
                        selected_item["image_path"],
                        width="stretch"
                    )

            with col2:

                st.markdown("### Your selected piece")

                st.markdown(
                    f"**Category:** {selected_item['category']}"
                )

                st.markdown(
                    f"**Dominant Color:** "
                    f"{selected_item['dominant_color']}"
                )

                st.markdown(
                    f"**Color Code:** "
                    f"`{selected_item['color_hex']}`"
                )

        st.markdown("")

        section_title(
            "02 — Choose Your Occasion"
        )

        selected_occasion = st.selectbox(
            "Where are you going?",
            options=OCCASIONS
        )

        st.markdown("")

        if st.button(
            "Create My Outfits",
            use_container_width=True
        ):

            with st.spinner(
                "Your AI stylist is creating outfit combinations..."
            ):

                recommendations = get_top_recommendations(
                    wardrobe_items,
                    selected_item,
                    selected_occasion
                )

                st.session_state["recommendations"] = recommendations

                st.session_state["selected_item_id"] = selected_item_id

                st.session_state["selected_occasion"] = selected_occasion

            st.success(
                "Your outfit recommendations are ready!"
            )

            st.info(
                "Open Your Recommendations to see your outfits."
            )


# ==========================================
# 11. YOUR RECOMMENDATIONS PAGE
# ==========================================

elif page == "Your Recommendations":

    page_hero(
        "MADE FOR YOUR STYLE",
        "Your Recommendations",
        "Three outfit combinations selected from your own wardrobe."
    )

    if "recommendations" not in st.session_state:

        st.info(
            "Your recommendations will appear here. "
            "Start by creating an outfit."
        )

    else:

        recommendations = st.session_state["recommendations"]

        selected_occasion = st.session_state[
            "selected_occasion"
        ]

        st.markdown(
            f"**Occasion:** {selected_occasion}"
        )

        if not recommendations:

            st.warning(
                "Not enough wardrobe items to create an outfit."
            )

        else:

            section_title(
                "Your Outfit Combinations"
            )

            st.caption(
                f"{len(recommendations)} personalized outfit recommendations"
            )

            for index, recommendation in enumerate(
                recommendations,
                start=1
            ):

                score = (
                    recommendation["final_score"] * 100
                )

                st.markdown("")

                with st.container(border=True):

                    header_col, score_col = st.columns(
                        [3, 1]
                    )

                    with header_col:

                        st.markdown(
                            f"### Look {index:02d}"
                        )

                        st.caption(
                            "PERSONALIZED OUTFIT COMBINATION"
                        )

                    with score_col:

                        st.metric(
                            label="Style Match",
                            value=f"{score:.2f}%"
                        )

                    outfit_items = recommendation["items"]

                    columns = st.columns(
                        len(outfit_items)
                    )

                    for col, item in zip(
                        columns,
                        outfit_items
                    ):

                        with col:

                            image_path = item["image_path"]

                            if os.path.exists(image_path):

                                st.image(
                                    image_path,
                                    width="stretch"
                                )

                            else:

                                st.warning("Image not found")

                            st.markdown(
                                f"**{item['category']}**"
                            )

                            st.caption(
                                item["dominant_color"]
                            )

                            st.code(
                                item["color_hex"]
                            )
