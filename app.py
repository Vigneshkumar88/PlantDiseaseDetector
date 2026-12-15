import streamlit as st
from PIL import Image
import tempfile
import os
from datetime import datetime

from predict import predict_image
from disease_info import disease_details


# Page configuration
st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS
st.markdown("""
<style>

.stApp {
    background-color: #f4f8f4;
}

.main-title {
    color: #176b3a;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    color: #64748b;
    font-size: 17px;
}

.result-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce8dc;
}

.nav-card {
    background: white;
    border: 1px solid #dce8dc;
    border-radius: 14px;
    padding: 18px;
    min-height: 150px;
}

.history-row {
    background: white;
    border: 1px solid #e2e8e2;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
}

[data-testid="stSidebar"] {
    background-color: #edf5ee;
}

</style>
""", unsafe_allow_html=True)


if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "page" not in st.session_state:
    st.session_state.page = "Home"


def navigate(page_name):
    st.session_state.page = page_name


def normalize_name(name):
    return name.replace("_", "").replace("-", "").replace(" ", "").lower()


def get_disease_details(disease_name):
    normalized_name = normalize_name(disease_name)
    return next(
        (
            details for key, details in disease_details.items()
            if normalize_name(key) == normalized_name
        ),
        None
    )


def format_disease_name(name):
    return (
        name.replace("___", " - ")
        .replace("__", " - ")
        .replace("_", " ")
        .replace("-", " ")
    )


# Sidebar navigation
st.sidebar.markdown("## 🌿 PlantCare AI")
st.sidebar.caption("AI Plant Disease Detection")

page = st.sidebar.radio(
    "Explore",
    ["Home", "Disease Detection", "Disease Library", "Analysis History", "About"],
    key="page",
    label_visibility="collapsed"
)

st.sidebar.divider()
st.sidebar.markdown("**Quick tips**")
st.sidebar.caption("Use a clear, close-up photo of a single leaf.")
st.sidebar.caption("Natural daylight gives the best analysis.")


# Home
if page == "Home":
    st.markdown(
        '<div class="main-title">Welcome to PlantCare AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">A simple AI assistant for identifying common plant leaf diseases</div>',
        unsafe_allow_html=True
    )
    st.divider()

    cards = st.columns(3)
    card_content = [
        ("🔍", "Detect a Disease", "Upload a leaf photograph and review the top predictions.", "Disease Detection"),
        ("📚", "Browse Disease Library", "Search supported plant and disease classes.", "Disease Library"),
        ("🕘", "View Analysis History", "Review diagnoses from this session.", "Analysis History"),
    ]

    for card, (icon, title, description, target) in zip(cards, card_content):
        with card:
            st.markdown(
                f'<div class="nav-card"><h3>{icon} {title}</h3><p>{description}</p></div>',
                unsafe_allow_html=True
            )
            st.button(
                f"Open {title}",
                key=f"home_{target}",
                use_container_width=True,
                on_click=navigate,
                args=(target,)
            )

    st.divider()
    left, right = st.columns([2, 1])
    with left:
        st.subheader("How it works")
        st.write(
            "PlantCare AI processes a leaf image with a ResNet18 model "
            "trained on the PlantVillage dataset and shows the three most likely classes."
        )
    with right:
        st.metric("Supported classes", "15")
        st.metric("Top predictions", "3")


# Disease Detection
elif page == "Disease Detection":
    st.markdown(
        '<div class="main-title">Plant Disease Detection</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Upload an image and let Artificial Intelligence analyze it</div>',
        unsafe_allow_html=True
    )
    st.divider()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Upload Plant Image")
        uploaded_file = st.file_uploader(
            "Choose a plant leaf photograph",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Plant Image", use_container_width=True)
            detect = st.button("🔍 Detect Disease", use_container_width=True, type="primary")
        else:
            st.info("Please upload a plant leaf image.")
            detect = False

    with col2:
        st.subheader("Analysis Results")

        if uploaded_file and detect:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
                image.save(temp_file.name)
                temp_path = temp_file.name

            try:
                with st.spinner("AI is analyzing the image..."):
                    results = predict_image(temp_path)

                st.success("Analysis completed!")

                for index, result in enumerate(results, start=1):
                    disease = result["disease"]
                    confidence = result["confidence"]
                    st.markdown(f"**{index}. {format_disease_name(disease)}**")
                    st.progress(confidence / 100)
                    st.caption(f"Confidence: {confidence:.2f}%")

                best_prediction = results[0]["disease"]
                matched_details = get_disease_details(best_prediction)

                history_entry = {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "disease": format_disease_name(best_prediction),
                    "confidence": results[0]["confidence"],
                }
                st.session_state.analysis_history.insert(0, history_entry)

                st.divider()
                st.subheader("Disease Information")

                if matched_details:
                    st.write("**Description:**", matched_details["description"])
                    st.write("**Cause:**", matched_details["cause"])
                    st.write("**Management:**", matched_details["treatment"])
                else:
                    st.info("Detailed information for this disease is not available yet.")

                if st.button("View in Disease Library"):
                    navigate("Disease Library")
                    st.rerun()

            finally:
                os.remove(temp_path)
        elif not uploaded_file:
            st.empty()


# Disease Library
elif page == "Disease Library":
    st.markdown(
        '<div class="main-title">Disease Library</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Browse the plant classes supported by this model</div>',
        unsafe_allow_html=True
    )
    st.divider()

    try:
        import json
        with open("class_names.json", "r") as file:
            class_names = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        class_names = []

    search = st.text_input("Search by plant or disease", placeholder="Example: tomato, healthy, blight")
    filtered_names = [
        name for name in class_names
        if search.lower() in format_disease_name(name).lower()
    ]

    st.caption(f"{len(filtered_names)} of {len(class_names)} classes shown")

    if not filtered_names:
        st.warning("No matching disease classes found.")
    else:
        selected = st.selectbox(
            "Choose a class",
            filtered_names,
            format_func=format_disease_name
        )

        details = get_disease_details(selected)
        st.subheader(format_disease_name(selected))

        if details:
            a, b = st.columns(2)
            with a:
                st.markdown("**Description**")
                st.write(details["description"])
                st.markdown("**Cause**")
                st.write(details["cause"])
            with b:
                st.markdown("**Management**")
                st.write(details["treatment"])
        else:
            st.info(
                "General information is not yet available for this class. "
                "Use the AI detector for a prediction and consult local agricultural guidance."
            )


# Analysis History
elif page == "Analysis History":
    st.markdown(
        '<div class="main-title">Analysis History</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Predictions made during this session</div>',
        unsafe_allow_html=True
    )
    st.divider()

    if not st.session_state.analysis_history:
        st.info("No analyses yet. Upload an image to create your first result.")
        if st.button("Go to Disease Detection", use_container_width=True):
            navigate("Disease Detection")
            st.rerun()
    else:
        if st.button("Clear history"):
            st.session_state.analysis_history = []
            st.rerun()

        for index, entry in enumerate(st.session_state.analysis_history):
            st.markdown(
                f"""
                <div class="history-row">
                    <strong>{index + 1}. {entry["disease"]}</strong>
                    <div>Confidence: {entry["confidence"]:.2f}%</div>
                    <small>{entry["time"]}</small>
                </div>
                """,
                unsafe_allow_html=True
            )


# About
elif page == "About":
    st.markdown(
        '<div class="main-title">About PlantCare AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">An educational AI project for plant health awareness</div>',
        unsafe_allow_html=True
    )
    st.divider()

    st.write("""
    PlantCare AI is an AI-powered plant disease detection application
    developed using Deep Learning. Users can upload photographs of
    plant leaves, and the trained AI model predicts possible diseases.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Technologies Used")
        st.markdown("""
        - Python
        - PyTorch
        - ResNet18
        - Convolutional Neural Networks
        - Transfer Learning
        - Streamlit
        - PlantVillage Dataset
        """)

    with col2:
        st.subheader("How It Works")
        st.markdown("""
        1. Upload a plant leaf photograph.
        2. The image is processed using Torchvision.
        3. ResNet18 analyzes the image.
        4. The model predicts the disease category.
        5. The app displays the top three predictions.
        """)

    st.info(
        "This application is an educational prototype. "
        "Predictions should be verified before making "
        "plant treatment decisions."
    )