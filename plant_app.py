
import os
import time
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image

st.set_page_config(
    page_title="PlantGuard AI",
    page_icon="🌿",
    layout="wide"
)

CUSTOM_PATH = "plant_disease_cnn.keras"
MOBILENET_PATH = "mobilenet_model.keras"
RESNET_PATH = "resnet50_model.keras"
EFFICIENTNET_PATH = "efficientnet_model_untrained.keras"

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #f8fafc;
}
h1, h2, h3, p, label {
    color: #f8fafc;
}
[data-testid="stMetric"] {
    background: #1e293b;
    padding: 18px;
    border-radius: 12px;
}
div[data-testid="stFileUploader"] {
    background: #1e293b;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    models = {}

    if os.path.exists(CUSTOM_PATH):
        models["Custom CNN"] = tf.keras.models.load_model(CUSTOM_PATH)

    if os.path.exists(MOBILENET_PATH):
        models["MobileNetV2"] = tf.keras.models.load_model(MOBILENET_PATH)

    if os.path.exists(RESNET_PATH):
        models["ResNet50"] = tf.keras.models.load_model(RESNET_PATH)

    return models


def prepare_image(image):
    image = image.resize((128, 128))
    array = np.array(image).astype("float32") / 255.0
    return np.expand_dims(array, axis=0)


def predict_disease(model, image_array, model_name):

    if model_name in ["MobileNetV2", "ResNet50"]:
        model_input = image_array * 255.0
    else:
        model_input = image_array

    start = time.perf_counter()

    prediction = model.predict(
        model_input,
        verbose=0
    )[0]

    elapsed = time.perf_counter() - start

    index = int(np.argmax(prediction))

    return {
        "disease": CLASS_NAMES[index],
        "confidence": float(prediction[index]) * 100,
        "time": elapsed,
        "predictions": prediction
    }


def display_disease(name):
    return name.replace("___", " - ").replace("_", " ")


st.title("🌿 PlantGuard AI")
st.caption("Deep Learning Based Plant Leaf Disease Detection System")

try:
    models = load_models()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

if not models:
    st.error("No trained model files found in the project folder.")
    st.stop()

st.success(f"{len(models)} trained model(s) loaded successfully")

tab1, tab2, tab3, tab4 = st.tabs([
    "Dashboard",
    "Disease Detection",
    "Model Comparison",
    "About Project"
])


with tab1:

    st.header("Project Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Images", "54,305")
    c2.metric("Disease Classes", "38")
    c3.metric("Available Models", len(models))
    c4.metric("Input Size", "128 × 128")

    st.subheader("Available Deep Learning Models")

    status_data = pd.DataFrame({
        "Model": [
            "Custom CNN",
            "MobileNetV2",
            "ResNet50",
            "EfficientNetB0"
        ],
        "Status": [
            "Loaded" if "Custom CNN" in models else "Not available",
            "Loaded" if "MobileNetV2" in models else "Not available",
            "Loaded" if "ResNet50" in models else "Not available",
            "Architecture saved - Not trained"
            if os.path.exists(EFFICIENTNET_PATH)
            else "Not available"
        ]
    })

    st.dataframe(
        status_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Upload a plant leaf image to compare predictions "
        "from all three trained models."
    )


with tab2:

    st.header("Plant Disease Detection")

    uploaded = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"],
        key="detection_upload"
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")
        image_array = prepare_image(image)

        left, right = st.columns([1, 1])

        with left:
            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

        with right:

            selected_model = st.selectbox(
                "Choose a trained model",
                list(models.keys())
            )

            if st.button("Detect Disease", type="primary"):

                result = predict_disease(
                    models[selected_model],
                    image_array,
                    selected_model
                )

                st.success(
                    f"Predicted Disease: "
                    f"{display_disease(result['disease'])}"
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Prediction Confidence",
                    f"{result['confidence']:.2f}%"
                )

                c2.metric(
                    "Prediction Time",
                    f"{result['time']:.4f} seconds"
                )

                st.subheader("Top 3 Predictions")

                top_indices = np.argsort(
                    result["predictions"]
                )[-3:][::-1]

                for index in top_indices:

                    confidence = float(
                        result["predictions"][index]
                    ) * 100

                    st.write(
                        f"{display_disease(CLASS_NAMES[index])}: "
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        float(result["predictions"][index])
                    )

        st.warning(
            "Predictions are limited to the 38 PlantVillage classes. "
            "Confidence is not a guarantee of correct diagnosis."
        )


with tab3:

    st.header("Model Performance Comparison")

    st.write(
        "Upload one image to compare all available trained models."
    )

    uploaded_compare = st.file_uploader(
        "Upload the same leaf image for comparison",
        type=["jpg", "jpeg", "png"],
        key="comparison_upload"
    )

    if uploaded_compare:

        compare_image = Image.open(
            uploaded_compare
        ).convert("RGB")

        compare_array = prepare_image(compare_image)

        st.image(
            compare_image,
            caption="Image Used For Comparison",
            width=300
        )

        if st.button("Compare All Models", type="primary"):

            results = []

            for model_name, model in models.items():

                result = predict_disease(
                    model,
                    compare_array,
                    model_name
                )

                results.append({
                    "Model": model_name,
                    "Predicted Disease": display_disease(
                        result["disease"]
                    ),
                    "Confidence (%)": round(
                        result["confidence"], 2
                    ),
                    "Prediction Time (seconds)": round(
                        result["time"], 4
                    )
                })

            results_df = pd.DataFrame(results)

            st.subheader("Prediction Results")

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Prediction Confidence Comparison")

            chart = px.bar(
                results_df,
                x="Model",
                y="Confidence (%)",
                color="Model",
                text="Confidence (%)",
                title="Prediction Confidence by Model"
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            st.subheader("Prediction Time Comparison")

            time_chart = px.bar(
                results_df,
                x="Model",
                y="Prediction Time (seconds)",
                color="Model",
                text="Prediction Time (seconds)",
                title="Prediction Time by Model"
            )

            st.plotly_chart(
                time_chart,
                use_container_width=True
            )

            st.subheader("Predicted Disease Comparison")

            for _, row in results_df.iterrows():

                st.write(
                    f"**{row['Model']}:** "
                    f"{row['Predicted Disease']}"
                )

    st.divider()

    st.subheader("Recorded Validation Accuracy")

    accuracy_data = pd.DataFrame({
        "Model": [
            "Custom CNN",
            "MobileNetV2",
            "ResNet50"
        ],
        "Validation Accuracy (%)": [
            93.78,
            95.03,
            23.75
        ]
    })

    st.caption(
        "Custom CNN and MobileNetV2 values are previously recorded "
        "validation results. ResNet50 was trained and evaluated on "
        "a smaller subset of 100 training batches and 30 validation "
        "batches. These results are not directly comparable."
    )

    accuracy_chart = px.bar(
        accuracy_data,
        x="Model",
        y="Validation Accuracy (%)",
        color="Model",
        text="Validation Accuracy (%)",
        title="Recorded Validation Accuracy"
    )

    st.plotly_chart(
        accuracy_chart,
        use_container_width=True
    )


with tab4:

    st.header("About PlantGuard AI")

    st.write("""
    PlantGuard AI is a deep learning based plant leaf disease
    detection application using the PlantVillage dataset.

    The system uses convolutional neural networks to identify
    plant diseases from uploaded leaf images.
    """)

    st.subheader("Dataset Details")

    st.write("Dataset: PlantVillage Color Dataset")
    st.write("Total Images: 54,305")
    st.write("Number of Classes: 38")
    st.write("Training Images: 43,444")
    st.write("Validation Images: 10,861")
    st.write("Image Dimensions: 128 × 128 RGB")

    st.subheader("Models Used")

    st.write("1. Custom Convolutional Neural Network")
    st.write("2. MobileNetV2 Transfer Learning")
    st.write("3. ResNet50 Transfer Learning")

    st.subheader("Limitations")

    st.write("""
    The model predicts only among the 38 classes represented in
    the PlantVillage dataset. Prediction confidence does not
    guarantee correctness. Real-world field images may produce
    different results and require additional validation.
    """)
