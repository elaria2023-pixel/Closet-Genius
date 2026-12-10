
import os
import sys
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download
from PIL import Image

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Closet Genius",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WARDROBE_DIR = os.path.join(APP_DIR, "wardrobe_images")

MODEL_REPO_ID = "Elaria-Shenoda18/closet-genius-model"
MODEL_FILENAME = "closet_genius_model.keras"

sys.path.insert(0, APP_DIR)

# ==========================================
# 3. IMPORT PROJECT MODULES
# ==========================================

from database.db import initialize_db, get_all_items_as_dicts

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

    print("STEP 1: Starting model download...", flush=True)

    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model"
    )

    print(
        f"STEP 2: Model downloaded successfully: {model_path}",
        flush=True
    )

    print("STEP 3: Loading model with TensorFlow...", flush=True)

    loaded_model = tf.keras.models.load_model(model_path)

    print("STEP 4: Model loaded successfully!", flush=True)

    return loaded_model


try:

    with st.spinner("Loading Closet Genius AI Model... Please wait."):

        model = load_trained_model()

except Exception as error:

    st.error("Failed to load the AI model.")
    st.exception(error)

    st.stop()

# ==========================================
# 5. INITIALIZE DATABASE
# ==========================================

# ==========================================
# 5. INITIALIZE DATABASE
# ==========================================

print("STEP 5: Initializing database...", flush=True)

initialize_db()

print("STEP 6: Database initialized successfully!", flush=True)

print("STEP 7: Starting Streamlit interface...", flush=True)

# ==========================================
# 6. LOAD WARDROBE DATA
# ==========================================

def load_wardrobe():

    return get_all_items_as_dicts()

# ==========================================
# 7. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #252B35;
    color: #F5F0E8;
}

[data-testid="stSidebar"] {
    background-color: #1D232C;
}

h1, h2, h3 {
    color: #F5F0E8;
}

p, label {
    color: #F5F0E8;
}

.stButton > button {
    background-color: #B99B7B;
    color: #252B35;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background-color: #D9B7A5;
    color: #252B35;
}

[data-testid="stFileUploader"] {
    background-color: #F5F0E8;
    border-radius: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)

print("STEP 8: Rendering sidebar navigation...", flush=True)
# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("👗 Closet Genius")
st.sidebar.caption("Your Personal Outfit Assistant")

page = st.sidebar.radio(
    "Navigation",
    [
        "My Wardrobe",
        "Create an Outfit",
        "Your Recommendations"
    ]
)

# ==========================================
# 9. MY WARDROBE PAGE
# ==========================================

if page == "My Wardrobe":

    st.title("My Wardrobe")
    st.write("All your clothing items in one place.")

    st.subheader("Add a New Clothing Item")

    uploaded_image = st.file_uploader(
        "Upload a clothing item image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption="Uploaded Clothing Item",
            width=220
        )

        if st.button("Add to My Wardrobe"):

            try:

                with st.spinner("Processing your clothing item..."):

                    add_wardrobe_item(uploaded_image, model)

                st.success("Item added successfully!")

                st.rerun()

            except Exception as error:

                st.error(f"Could not add item: {error}")

    st.divider()

    st.subheader("Your Clothing Items")

    wardrobe_items = load_wardrobe()

    if not wardrobe_items:

        st.info(
            "Your wardrobe is empty. Add your first clothing item."
        )

    else:

        st.write(f"Total Items: {len(wardrobe_items)}")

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

                    st.markdown(f"**{item['category']}**")

                    st.caption(f"Item ID: {item['id']}")

                    st.write(
                        f"Color: {item['dominant_color']}"
                    )

                    st.code(item["color_hex"])

# ==========================================
# 10. CREATE AN OUTFIT PAGE
# ==========================================

elif page == "Create an Outfit":

    st.title("Create an Outfit")

    st.write("Choose one item and select your occasion.")

    wardrobe_items = load_wardrobe()

    if not wardrobe_items:

        st.warning(
            "Your wardrobe is empty. Add items first."
        )

    else:

        item_options = {
            f"{item['category']} - {item['dominant_color']} (ID: {item['id']})": item["id"]
            for item in wardrobe_items
        }

        selected_item_label = st.selectbox(
            "Select one clothing item",
            options=list(item_options.keys())
        )

        selected_item_id = item_options[selected_item_label]

        selected_item = next(
            item for item in wardrobe_items
            if item["id"] == selected_item_id
        )

        st.image(
            selected_item["image_path"],
            width=220
        )

        st.markdown(
            f"**Selected Category:** {selected_item['category']}"
        )

        st.markdown(
            f"**Dominant Color:** {selected_item['dominant_color']}"
        )

        selected_occasion = st.selectbox(
            "Select the occasion",
            options=OCCASIONS
        )

        if st.button("Get Recommendations"):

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

# ==========================================
# 11. YOUR RECOMMENDATIONS PAGE
# ==========================================

elif page == "Your Recommendations":

    st.title("Your Recommendations")

    st.write(
        "Here are your personalized outfit combinations."
    )

    if "recommendations" not in st.session_state:

        st.info(
            "No recommendations yet. "
            "Go to Create an Outfit to get started."
        )

    else:

        recommendations = st.session_state["recommendations"]

        selected_occasion = st.session_state["selected_occasion"]

        st.markdown(
            f"**Occasion:** {selected_occasion}"
        )

        if not recommendations:

            st.warning(
                "Not enough wardrobe items to create an outfit."
            )

        else:

            st.markdown(
                f"**Number of Recommendations:** {len(recommendations)}"
            )

            for index, recommendation in enumerate(
                recommendations,
                start=1
            ):

                st.markdown("---")

                st.subheader(
                    f"Outfit Recommendation {index}"
                )

                score = recommendation["final_score"] * 100

                st.metric(
                    label="Final Score",
                    value=f"{score:.2f}%"
                )

                outfit_items = recommendation["items"]

                columns = st.columns(len(outfit_items))

                for col, item in zip(columns, outfit_items):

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

                st.write("")
