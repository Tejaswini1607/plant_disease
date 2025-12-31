import streamlit as st
import numpy as np
import json
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model
import cv2

# ===============================
# 🔧 Load model and data
# ===============================
model = load_model("cnn_model_partial.h5")

# Load class labels
with open("class_labels.json") as f:
    class_labels = json.load(f)

# Load recommendations
with open("recommendations_crop_stage.json") as f:
    recommendations = json.load(f)

# ===============================
# 🌿 Streamlit UI
# ===============================
st.title("🌿 Plant Disease Stage Predictor")

uploaded_file = st.file_uploader(
    "📤 Upload a leaf image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        # ===============================
        # 📷 Load & display image
        # ===============================
        img_display = Image.open(uploaded_file).convert("RGB")
        st.image(img_display, caption="Uploaded Image", use_container_width=True)

        # ===============================
        # 🍃 Basic leaf validation
        # ===============================
        def is_leaf_colored(image_np):
            hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
            lower_green = np.array([25, 40, 40])
            upper_green = np.array([85, 255, 255])
            mask = cv2.inRange(hsv, lower_green, upper_green)
            green_ratio = np.sum(mask > 0) / (image_np.shape[0] * image_np.shape[1])
            return green_ratio > 0.2

        rgb_img = np.array(img_display)

        if not is_leaf_colored(rgb_img):
            st.error("❌ This does not appear to be a leaf image.")
            st.stop()

        # ===============================
        # 🔍 Preprocess & Predict
        # ===============================
        img = img_display.resize((128, 128))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        predicted_index = int(np.argmax(prediction))
        predicted_class = class_labels[str(predicted_index)]

        # ===============================
        # 🔐 Confidence score
        # ===============================
        confidence = float(np.max(prediction)) * 100

        # ===============================
        # 🧠 Parse prediction
        # ===============================
        parts = predicted_class.split("___")
        if len(parts) != 3:
            st.error("❌ Unable to parse predicted class label.")
            st.stop()

        stage, crop, _ = parts

        # ===============================
        # 📊 Display results
        # ===============================
        st.markdown(f"### 🧪 Predicted Stage: `{stage.replace('_', ' ').title()}`")
        st.markdown(f"### 🌱 Crop Detected: `{crop}`")
        st.markdown(f"### 📊 Confidence Score: `{confidence:.2f}%`")

        if confidence < 60:
            st.warning("⚠️ Low confidence prediction. Please upload a clearer image.")

        # ===============================
        # 📋 Recommendations
        # ===============================
        if crop in recommendations and stage in recommendations[crop]:
            recs = recommendations[crop][stage]

            st.markdown("### 🏠 Home Remedies")
            for r in recs.get("home_remedy", []):
                st.write("- " + r)

            st.markdown("### 🧪 Pesticides")
            for r in recs.get("pesticide", []):
                st.write("- " + r)

            st.markdown("### 🌾 Agronomy Practices")
            for r in recs.get("agronomy", []):
                st.write("- " + r)
        else:
            st.warning("⚠️ No recommendations found for this crop and stage.")

    except UnidentifiedImageError:
        st.error("❌ Invalid image file. Please upload a valid image.")
    except Exception as e:
        st.error(f"❌ An unexpected error occurred: {e}")
