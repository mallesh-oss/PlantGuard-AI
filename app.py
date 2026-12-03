
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CLASS_NAMES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

DISEASE_INFO = {
    "Apple_scab": (
        "Fungal disease",
        "Apple scab can cause dark, scabby spots on leaves and fruit.",
        "Remove fallen infected leaves and seek local agricultural guidance."
    ),
    "Black_rot": (
        "Fungal disease",
        "Black rot may cause dark lesions on leaves and fruit.",
        "Remove infected plant material and monitor nearby plants."
    ),
    "Cedar_apple_rust": (
        "Fungal disease",
        "This disease can cause yellow-orange spots on apple leaves.",
        "Monitor leaf symptoms and seek advice about local disease management."
    ),
    "Powdery_mildew": (
        "Fungal disease",
        "Powdery mildew commonly appears as a white powder-like coating on leaves.",
        "Improve air circulation and seek appropriate plant-care advice."
    ),
    "Bacterial_spot": (
        "Bacterial disease",
        "Bacterial spot may cause small dark or water-soaked spots on leaves.",
        "Avoid handling wet plants and seek local agricultural guidance."
    ),
    "Early_blight": (
        "Fungal disease",
        "Early blight often causes brown spots with concentric ring patterns.",
        "Remove affected leaves where appropriate and avoid overhead watering."
    ),
    "Late_blight": (
        "Disease commonly caused by an oomycete pathogen",
        "Late blight may cause dark, water-soaked patches on leaves.",
        "Isolate potentially affected plants and seek prompt agricultural advice."
    ),
    "Leaf_Mold": (
        "Fungal disease",
        "Leaf mold can produce yellow patches and mold growth, often on the underside of leaves.",
        "Improve ventilation and avoid excess leaf moisture."
    ),
    "Septoria_leaf_spot": (
        "Fungal disease",
        "Septoria leaf spot often produces small circular spots with pale centers.",
        "Remove infected plant debris and avoid splashing water onto leaves."
    ),
    "Tomato_mosaic_virus": (
        "Viral disease",
        "Tomato mosaic virus may cause mottled leaf patterns and distorted growth.",
        "Avoid spreading sap between plants and seek expert advice."
    ),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Viral disease",
        "Symptoms may include yellowing, curling leaves and reduced plant growth.",
        "Monitor for whiteflies and seek local agricultural guidance."
    ),
    "Haunglongbing": (
        "Bacterial disease associated with citrus greening",
        "Citrus greening may cause uneven yellowing and declining plant health.",
        "Contact a local agricultural specialist for confirmation and guidance."
    ),
    "Spider_mites": (
        "Pest infestation",
        "Spider mites can cause tiny pale spots, leaf discoloration and fine webbing.",
        "Inspect leaf undersides and seek suitable pest-management advice."
    ),
    "Common_rust": (
        "Fungal disease",
        "Common rust can produce reddish-brown raised pustules on corn leaves.",
        "Monitor affected leaves and seek local crop-management guidance."
    ),
    "Northern_Leaf_Blight": (
        "Fungal disease",
        "Northern leaf blight can produce long, cigar-shaped lesions on corn leaves.",
        "Remove crop debris where appropriate and seek agricultural guidance."
    )
}

st.markdown("""
<style>
.stApp {
    background-color: #EAF4EC;
    color: #243B2D;
}

header[data-testid="stHeader"] {
    background-color: #EAF4EC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

h1, h2, h3, h4 {
    color: #176B45 !important;
}

p, label, li, .stMarkdown {
    color: #294635;
}

.main-title {
    color: #176B45 !important;
    text-align: center;
    font-size: 44px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    color: #607568 !important;
    text-align: center;
    font-size: 17px;
    margin-bottom: 30px;
}

.section-title {
    color: #176B45;
    font-size: 25px;
    font-weight: 750;
}

.result-card {
    background-color: #FFFFFF;
    border: 1px solid #D2E5D6;
    border-radius: 16px;
    padding: 24px;
    margin-top: 12px;
    margin-bottom: 12px;
}

.result-name {
    color: #176B45 !important;
    font-size: 27px;
    font-weight: 750;
}

.small-text {
    color: #607568 !important;
    font-size: 14px;
}

.info-card {
    background-color: #FFFFFF;
    border-left: 5px solid #218653;
    border-radius: 12px;
    padding: 18px;
    margin: 12px 0;
}

div.stButton > button {
    background-color: #176B45;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover {
    background-color: #105536;
    color: #FFFFFF !important;
    border: none;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #D2E5D6;
    padding: 18px;
    border-radius: 13px;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #176B45 !important;
}

div[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 2px dashed #82B994;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stFileUploader"] * {
    color: #294635 !important;
}

div[data-testid="stProgress"] > div {
    background-color: #D2E5D6;
}

div[data-testid="stProgress"] div[role="progressbar"] {
    background-color: #218653;
}

.stAlert {
    border-radius: 12px;
}

hr {
    border-color: #C9DFCE;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_cnn.keras")


def get_disease_information(disease):
    if "healthy" in disease.lower():
        return (
            "Healthy",
            "No disease category was identified in this prediction.",
            "Continue regular plant care and monitor the leaves."
        )

    for key, information in DISEASE_INFO.items():
        if key.lower() in disease.lower():
            return information

    return (
        "Disease category",
        "The model identified this disease label, but detailed information is not available in this application yet.",
        "Inspect the plant carefully and consult an agricultural expert for confirmation."
    )


def predict_disease(image, model):
    image = image.resize((128, 128))
    image_array = np.array(image).astype("float32") / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index]) * 100

    return CLASS_NAMES[predicted_index], confidence


st.markdown(
    '<div class="main-title">🌿 PlantCare AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Plant Leaf Disease Detection Using Convolutional Neural Networks</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="result-card">
    <h3>Welcome to PlantCare AI</h3>
    <p>Upload a plant leaf image to analyze its condition using our trained CNN model.</p>
    <p class="small-text">The system recognizes 38 plant disease and healthy-leaf categories.</p>
</div>
""", unsafe_allow_html=True)

st.write("")

st.markdown(
    '<div class="section-title">📷 Upload Leaf Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a clear plant leaf image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG or PNG image."
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        image_col, details_col = st.columns([1, 1], gap="large")

        with image_col:
            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

        with details_col:
            st.markdown("### Ready for analysis?")
            st.write("Click below to analyze the uploaded leaf image.")

            if st.button("🌱 Detect Disease", use_container_width=True):
                with st.spinner("Analyzing leaf image..."):
                    model = load_model()
                    predicted_class, confidence = predict_disease(
                        image, model
                    )

                    plant, disease = predicted_class.split("___", 1)

                    st.session_state["result"] = {
                        "plant": plant.replace("_", " ").replace(",", ""),
                        "disease": disease,
                        "class": predicted_class,
                        "confidence": confidence
                    }

        if "result" in st.session_state:
            result = st.session_state["result"]

            st.divider()

            st.markdown(
                '<div class="section-title">📊 Detection Results</div>',
                unsafe_allow_html=True
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Plant Identified", result["plant"])

            with col2:
                st.metric(
                    "Prediction",
                    result["disease"].replace("_", " ")
                )

            with col3:
                st.metric(
                    "Model Confidence",
                    f'{result["confidence"]:.2f}%'
                )

            st.markdown("#### Confidence Level")
            st.progress(
                min(100, max(0, int(round(result["confidence"]))))
            )

            category, description, recommendation = (
                get_disease_information(result["disease"])
            )

            if category == "Healthy":
                st.success("🌿 The model classified this leaf as healthy.")
            else:
                st.warning("⚠️ The model identified a possible disease category.")

            st.markdown(
                '<div class="section-title">🦠 Disease Information</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-name">
                        {result["disease"].replace("_", " ")}
                    </div>
                    <p><b>Plant:</b> {result["plant"]}</p>
                    <p><b>Category:</b> {category}</p>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-title">💡 Recommended Next Steps</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="info-card">
                    <p>{recommendation}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Note: This is an AI model prediction, not a confirmed "
                "plant diagnosis. Confidence is not a guarantee of accuracy. "
                "Consult an agricultural expert before taking treatment decisions."
            )

    except Exception as error:
        st.error(f"Unable to process the image: {error}")

else:
    st.info("Please upload a leaf image to begin disease detection.")

st.divider()

st.markdown("""
<p style="text-align:center; color:#607568;">
    🌿 PlantCare AI | Plant Leaf Disease Detection Using CNN
    <br>
    Academic Project
</p>
""", unsafe_allow_html=True)
