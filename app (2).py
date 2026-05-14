import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
import pathlib

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Brain Tumor Detection", layout="centered")

# ------------------ HEADER ------------------
st.markdown(
    """
    <h1 style="display:flex; align-items:center;">
        <img src="https://cdn-icons-png.flaticon.com/512/6969/6969728.png" width="50" style="margin-right:10px;">
         Brain Tumor Detection App
    </h1>
    """,
    unsafe_allow_html=True
)

# ------------------ LOAD MODEL ------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "final_model.keras"

if not MODEL_PATH.exists():
    st.error("❌ Model file not found. Put final_model.keras inside app folder")
    st.stop()

model = load_model(MODEL_PATH)

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

# ------------------ GET LAST CONV LAYER ------------------
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            return layer.name
    return None

last_conv_layer_name = get_last_conv_layer(model)

# ------------------ GRAD-CAM ------------------
def gradcam(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)

    return heatmap.numpy()

# ------------------ OVERLAY ------------------
def overlay(img, heatmap):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

# ------------------ FILE UPLOAD ------------------
uploaded_file = st.file_uploader("📤 Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    confidence = np.max(prediction) * 100
    class_index = np.argmax(prediction)
    tumor_type = class_names[class_index]

    st.image(img, caption="Uploaded MRI Image", use_column_width=True)

    # ------------------ STEP 1: TUMOR / NO TUMOR ------------------
    if tumor_type == "notumor":
        st.success("✅ Prediction: NO TUMOR")
        st.info(f"📊 Confidence: {confidence:.2f}%")
        st.success("🎉 No treatment required")

    else:
        st.error("⚠️ Prediction: TUMOR DETECTED")

        # ------------------ STEP 2: TYPE ------------------
        st.success(f"🧬 Tumor Type: {tumor_type.upper()}")

        # ------------------ STEP 3: TREATMENT ------------------
        st.warning("🏥 Recommended Treatment: SURGERY")

        # ------------------ STEP 4: COST ------------------
        st.info("💰 Surgery Cost: ₹2,00,000 – ₹4,00,000")

        # ------------------ STEP 5: HEATMAP ------------------
        st.subheader("🔥 Tumor Area Highlight")

        try:
            if last_conv_layer_name is None:
                st.error("❌ No convolution layer found")
            else:
                heatmap = gradcam(img_array, model, last_conv_layer_name)
                result_img = overlay(np.array(img), heatmap)
                st.image(result_img, caption="Tumor Highlighted Area")
        except Exception as e:
            st.error(f"Grad-CAM Error: {e}")

    # ------------------ CONFIDENCE ------------------
    st.info(f"📊 Confidence: {confidence:.2f}%")

# ------------------ GRAPHS ------------------
st.subheader("📊 Training Performance")

if os.path.exists(BASE_DIR / "../results/acc.png"):
    st.image(str(BASE_DIR / "../results/acc.png"))

if os.path.exists(BASE_DIR / "../results/loss.png"):
    st.image(str(BASE_DIR / "../results/loss.png"))