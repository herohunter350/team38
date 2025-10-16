import streamlit as st
import os
import joblib
# Import utility functions directly from utils.py (assuming they are in the same folder or path configured)
# For this setup, we assume utils.py is importable. If you run "streamlit run app.py" 
# from the parent directory, this import works.
from utils import extract_text_from_pdf, extract_text_from_docx, clean_text


# --- Configuration ---
# Correct paths (since you're running from the team38/ folder)
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "resume_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")


# --- Load Resources Safely ---
# Load trained model and vectorizer
try:
    if not all(os.path.exists(p) for p in [MODEL_PATH, VECTORIZER_PATH]):
        st.error(f"❌ Required files not found in the '{MODEL_DIR}/' folder. Please run 'python model_training.py' first.")
        st.stop()
    
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    
except Exception as e:
    st.error(f"❌ Error loading model or vectorizer: {e}")
    st.stop()


# --- Streamlit Page Setup ---
st.set_page_config(page_title="Resume Analyzer ", page_icon="📄", layout="centered")
st.title("📄 Resume Analyzer ")
st.markdown("Upload your resume (`.pdf` or `.docx`) and let AI analyze your professional domain!")

# Create uploads folder if not exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# --- File Uploader and Processing ---
uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx"], accept_multiple_files=False)

if uploaded_file is not None:
    
    # Use a temporary, unique file path to save the uploaded file
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    
    # Save the uploaded file temporarily
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # --- Text Extraction ---
    with st.spinner("Extracting text from resume..."):
        if uploaded_file.name.endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
        else:
            text = extract_text_from_docx(file_path)

    # --- Preprocessing and Prediction ---
    if text.strip():
        with st.spinner("Analyzing content and predicting domain..."):
            cleaned_text = clean_text(text)
            
            # The key fix: transform the *cleaned* text using the loaded vectorizer
            text_vector = vectorizer.transform([cleaned_text])
            
            # Predict job domain
            prediction = model.predict(text_vector)[0]

        # --- Display Output ---
        st.subheader("🎉 Analysis Result")
        st.success(f"Predicted Domain: **{prediction}**")

        st.write("---")
        with st.expander("🧾 View Extracted and Cleaned Text"):
            st.markdown(f"**Cleaned Text Length:** {len(cleaned_text)} characters")
            st.code(cleaned_text[:2000] + "..." if len(cleaned_text) > 2000 else cleaned_text, language='text')

    else:
        st.warning("Could not extract enough readable text from the uploaded file.")

    # Clean up the temporary file (optional but good practice)
    # os.remove(file_path)
    
