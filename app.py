import os
import pickle

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from google import genai
from google.genai import types

st.set_page_config(page_title="Skin Disease Classifier", page_icon="🩺", layout="centered")

MODEL_PATH = "skin.pkl"

# Order MUST match train_data.class_indices from your training notebook
# (DermNet folders, alphabetical).
CLASS_NAMES = [
    "Acne and Rosacea",
    "Actinic Keratosis, Basal Cell Carcinoma and other Malignant Lesions",
    "Atopic Dermatitis",
    "Bullous Disease",
    "Cellulitis, Impetigo and other Bacterial Infections",
    "Eczema",
    "Exanthems and Drug Eruptions",
    "Hair Loss, Alopecia and other Hair Diseases",
    "Herpes, HPV and other STDs",
    "Light Diseases and Disorders of Pigmentation",
    "Lupus and other Connective Tissue Diseases",
    "Melanoma Skin Cancer, Nevi and Moles",
    "Nail Fungus and other Nail Disease",
    "Poison Ivy and other Contact Dermatitis",
    "Psoriasis, Lichen Planus and related Diseases",
    "Scabies, Lyme Disease and other Infestations and Bites",
    "Seborrheic Keratoses and other Benign Tumors",
    "Systemic Disease",
    "Tinea, Ringworm, Candidiasis and other Fungal Infections",
    "Urticaria (Hives)",
    "Vascular Tumors",
    "Vasculitis",
    "Warts, Molluscum and other Viral Infections",
]

st.markdown("""
<style>
    .hero { text-align: center; padding: 2rem 1rem; border-radius: 20px; color: white;
            background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); margin-bottom: 1.5rem; }
    .hero h1 { color: white; margin: 0; padding: 0; }
    .hero p { color: #cfe8ef; margin: .5rem 0 0 0; }
    .result-box { padding: 1.5rem; border-radius: 20px; text-align: center; color: white;
                  background: linear-gradient(135deg, #134e5e, #2a7f62); margin: 1rem 0; }
    .disease { font-size: 1.8rem; font-weight: 800; }
</style>
""", unsafe_allow_html=True)


def get_default_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def is_skin_image(uploaded_file, api_key):
    """Use Gemini to reject photos that are not of skin, hair or nails."""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=uploaded_file.getvalue(),
                                      mime_type=uploaded_file.type or "image/jpeg"),
                "Is this a close-up photo of human skin, scalp, hair or nails? "
                "Reply with ONLY 'YES' or 'NO'.",
            ],
        )
        return response.text.strip().upper().startswith("YES"), None
    except Exception as e:
        return False, str(e)


def preprocess_image(uploaded_file, input_shape):
    uploaded_file.seek(0)
    img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    _, height, width, _ = input_shape
    arr = np.array(img.resize((width, height)), dtype="float32") / 255.0  # same as rescale=1./255
    return np.expand_dims(arr, axis=0)


def predict_top3(image, model):
    probs = model.predict(image, verbose=0)[0]
    return [(CLASS_NAMES[i], float(probs[i])) for i in np.argsort(probs)[::-1][:3]]


def main():
    default_key = get_default_api_key()
    with st.sidebar:
        st.header("⚙️ Settings")
        use_gemini = st.toggle("Verify image with Gemini", value=bool(default_key))
        api_key = default_key
        if use_gemini and not default_key:
            api_key = st.text_input("Gemini API Key", type="password")

    st.markdown("""
    <div class="hero">
        <h1>🩺 Skin Disease Classifier</h1>
        <p>CNN that predicts 23 skin disease categories</p>
    </div>
    """, unsafe_allow_html=True)

    st.warning("This is a student project, not a medical diagnosis. Please see a dermatologist, "
               "especially for a mole or sore that is changing, bleeding or not healing.")

    try:
        model = load_model()
    except Exception as e:
        st.error(f"❌ Could not load '{MODEL_PATH}': {e}")
        st.stop()

    upload_tab, camera_tab = st.tabs(["📁 Upload Image", "📷 Use Camera"])
    with upload_tab:
        uploaded = st.file_uploader("Choose a skin image", type=["png", "jpg", "jpeg", "jfif"])
    with camera_tab:
        photo = st.camera_input("Take a photo") if st.toggle("Turn on camera") else None

    source = photo or uploaded
    if source is None:
        return

    st.image(source, caption="Your Image", width="stretch")

    if st.button("🔍 Predict Disease", type="primary", width="stretch"):
        if use_gemini:
            if not api_key:
                st.warning("⚠️ Enter your Gemini API Key or turn off verification.")
                st.stop()
            with st.spinner("Checking the image..."):
                valid, error = is_skin_image(source, api_key)
            if error:
                st.error(f"❌ Gemini API Error: {error}")
                st.stop()
            if not valid:
                st.error("🚫 Please upload a clear photo of skin, hair or nails.")
                st.stop()

        try:
            with st.spinner("Analyzing..."):
                results = predict_top3(preprocess_image(source, model.input_shape), model)
        except Exception as e:
            st.error(f"❌ Error making prediction: {e}")
            st.stop()

        st.markdown(f"""
        <div class="result-box">
            <div>Predicted Disease</div>
            <div class="disease">{results[0][0]}</div>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Top 3 possibilities")
        for name, prob in results:
            st.progress(min(prob, 1.0), text=f"{name}: {prob * 100:.1f}%")


if __name__ == "__main__":
    main()
