import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Pretrained multilingual language detection model
MODEL_NAME = "papluca/xlm-roberta-base-language-detection"

# Use Streamlit's caching so the model doesn't reload on every interaction
@st.cache_resource
def load_model():
    print("Loading language detection model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    print("Model loaded successfully!")
    return tokenizer, model

tokenizer, model = load_model()

language_map = {
    "af": "Afrikaans", "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish",
    "fr": "French", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "jv": "Javanese",
    "ka": "Georgian", "ko": "Korean", "ml": "Malayalam", "mr": "Marathi",
    "my": "Burmese", "ne": "Nepali", "nl": "Dutch", "pa": "Punjabi",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sd": "Sindhi",
    "si": "Sinhala", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil",
    "te": "Telugu", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese"
}

def predict_language(text):
    # 1. Validation: check for empty input
    if len(text.strip()) == 0:
        return {"Error": 1.0}

    # 2. Tokenize the input string into tensors
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    # 3. Model Inference (disable gradient calculation for testing)
    with torch.no_grad():
        outputs = model(**inputs)

    # 4. Convert logits (raw scores) to probabilities
    probs = torch.softmax(outputs.logits, dim=1)[0]

    # 5. Map output probabilities to language labels stored in model configuration
    results = {}
    for idx, prob in enumerate(probs):
        lang_label_code = model.config.id2label[idx]
        full_lang_name = language_map.get(lang_label_code, lang_label_code) # Use full name if available, else code
        results[full_lang_name] = float(prob)

    # 6. Sort to get top classes like Gradio's num_top_classes=3
    sorted_results = dict(sorted(results.items(), key=lambda item: item[1], reverse=True)[:3])
    return sorted_results

# --- Streamlit UI ---

st.title("🌐 Multilingual Language Detector")

st.markdown("""
Enter text in any language (e.g., English, Arabic, French, German, Spanish)
and the Transformer model will predict which language it belongs to.
"""
)

# Examples dropdown (replaces Gradio's examples list)
examples = [
    "", # Default empty
    "Hello, how are you doing today?",
    "مرحبا، كيف حالك اليوم؟",
    "Bonjour, comment allez-vous aujourd'hui?",
    "Hola, ¿cómo estás hoy?",
    "Guten Tag, wie geht es Ihnen heute?"
]
selected_example = st.selectbox("Try an example:", examples)

# Text input area
user_input = st.text_area(
    "Or type your own sentence:", 
    value=selected_example,
    height=100, 
    placeholder="Type any sentence in any language here..."
)

# Submit button
if st.button("Detect Language"):
    if user_input.strip():
        with st.spinner("Analyzing text..."):
            predictions = predict_language(user_input)
            
            if "Error" in predictions:
                st.error("Please enter valid text.")
            else:
                st.subheader("Top Predictions:")
                # Display results with progress bars simulating Gradio's Label output
                for lang, prob in predictions.items():
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        st.write(f"**{lang}**")
                    with col2:
                        st.progress(prob, text=f"{prob*100:.1f}%")
    else:
        st.warning("Please enter some text before predicting.")

with open("streamlit_app.py", "w") as f:
    f.write(streamlit_app_code)

print("Streamlit app 'streamlit_app.py' created. Now launching...")
