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
dream_job = st.selectbox("Select your Dream Job Role", options=model.classes_)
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
            probabilities = model.predict_proba(text_vector)[0]
            
            dream_job_index = list(model.classes_).index(dream_job)
            dream_job_prob = probabilities[dream_job_index]
            confidence_score = round(dream_job_prob * 100, 2)

        # --- Display Output ---
        st.subheader("🎉 Analysis Result")
        st.success(f"Predicted Domain: **{prediction}**")

        st.info(f"Dream Job Role: **{dream_job}**")
        st.metric(label=f"Resume alignment Score for {dream_job}", value=f"{confidence_score}%")

        # --- Calculate Missing Skills ---
        from utils import DREAM_JOB_SKILLS
        
        # 1. Look up the handcrafted required skills for the selected dream job
        required_skills = DREAM_JOB_SKILLS.get(dream_job, [])
        
        # 2. Find which of these skills are MISSING from the cleaned resume text
        missing_skills = []
        for skill in required_skills:
            # Check if the exact phrase or keyword is in the resume text
            if skill.lower() not in cleaned_text.lower():
                missing_skills.append(skill)
                
        # 3. Only get the top 8 missing skills so we don't overwhelm the user
        missing_skills = missing_skills[:8]

        # --- Display Missing Skills ---
        if missing_skills:
            st.write("---")
            st.subheader(f"🎯 Skills you need for {dream_job}")
            st.write(f"Add these keywords to your resume to reach an 80-90% alignment score:")
            
            # Display skills as badges
            skills_html = ""
            for skill in missing_skills:
                skills_html += f"<span style='display:inline-block; background-color:#e0e0e0; color:#333; padding:5px 12px; margin:4px; border-radius:15px; font-size:14px; font-weight:500;'>{skill}</span>"
            st.markdown(skills_html, unsafe_allow_html=True)

        st.write("---")
        st.subheader(f"📺 Upskilling for {dream_job}")
        st.write("Here are some YouTube search links to help you achieve your dream job:")
        
        base_youtube_url = "https://www.youtube.com/results?search_query="
        import urllib.parse
        job_query = urllib.parse.quote_plus(dream_job)
        
        # --- YouTube Visual Cards ---
        youtube_logo_url = "https://upload.wikimedia.org/wikipedia/commons/b/b8/YouTube_Logo_2017.svg"
        
        def create_yt_card(title, query):
            link = f"{base_youtube_url}{query}"
            return f"""
            <a href="{link}" target="_blank" style="text-decoration: none; color: inherit;">
                <div style="
                    display: flex; 
                    align-items: center; 
                    padding: 10px; 
                    margin-bottom: 10px;
                    border: 1px solid #ddd; 
                    border-radius: 8px; 
                    background-color: #f9f9f9;
                    transition: transform 0.2s;
                " onmouseover="this.style.transform='scale(1.02)'" onmouseout="this.style.transform='scale(1)'">
                    <img src="{youtube_logo_url}" width="60" style="margin-right: 15px;">
                    <div>
                        <h4 style="margin: 0; color: #333; font-size: 16px;">{title}</h4>
                        <p style="margin: 0; color: #666; font-size: 12px;">Click to search YouTube</p>
                    </div>
                </div>
            </a>
            """

        st.markdown(create_yt_card(f"Top skills required for {dream_job}", f"top+skills+required+for+{job_query}"), unsafe_allow_html=True)
        st.markdown(create_yt_card(f"How to crack the {dream_job} interview", f"how+to+crack+the+{job_query}+interview"), unsafe_allow_html=True)
        st.markdown(create_yt_card(f"{dream_job} complete roadmap", f"{job_query}+complete+roadmap"), unsafe_allow_html=True)

        st.write("---")
        with st.expander("🧾 View Extracted and Cleaned Text"):
            st.markdown(f"**Cleaned Text Length:** {len(cleaned_text)} characters")
            st.code(cleaned_text[:2000] + "..." if len(cleaned_text) > 2000 else cleaned_text, language='text')

        # --- PHASE 3: RAG ATS Score Generator ---
        st.write("---")
        st.header("🤖 AI ATS Score Generator")
        st.write("Paste a Job Description (JD) below to see how well your resume matches!")
        
        jd_input = st.text_area("Paste Job Description here:", height=150)
        
        if st.button("Generate ATS Score"):
            if jd_input.strip():
                with st.spinner("AI is analyzing your resume against the JD..."):
                    from rag_utils import evaluate_ats_match
                    
                    # We pass the RAW text instead of cleaned_text so the AI has 
                    # full context of grammar, formatting, and soft skills!
                    ats_result = evaluate_ats_match(text, jd_input)
                    st.markdown(ats_result)
            else:
                st.warning("⚠️ Please paste a Job Description first.")

        # --- PHASE 4: Interactive Resume Q&A Chatbot ---
        st.write("---")
        st.header("💬 Talk to your Resume")
        st.write("Ask any questions about your experience, skills, or projects!")
        
        # Initialize the vector database only once per new file
        # We use session state to track which file is currently indexed
        if "resume_indexed" not in st.session_state or st.session_state.resume_indexed != uploaded_file.name:
            with st.spinner("Indexing your resume for Q&A... This only happens once."):
                from rag_utils import create_resume_index
                create_resume_index(text)
                st.session_state.resume_indexed = uploaded_file.name
                # Reset chat history for the new resume
                st.session_state.messages = [{"role": "assistant", "content": "Hello! I've read your resume. What would you like to know?"}]

        # Display the chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [{"role": "assistant", "content": "Hello! I've read your resume. What would you like to know?"}]
            
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])
            
        # Handle user input
        if user_question := st.chat_input("Ask a question about this resume..."):
            # Add user message to state and display it
            st.session_state.messages.append({"role": "user", "content": user_question})
            st.chat_message("user").write(user_question)
            
            # Fetch answer from RAG pipeline
            with st.spinner("Thinking..."):
                from rag_utils import get_rag_chain
                try:
                    rag_chain = get_rag_chain()
                    # Invoking the LCEL chain
                    response = rag_chain.invoke({"input": user_question})
                    # In normal langchain create_retrieval_chain, the key is usually 'answer'
                    answer = response.get("answer", "I couldn't find an answer.")
                except Exception as e:
                    answer = f"Sorry, an error occurred during generation: {e}"
                
            # Add assistant message to state and display it
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.chat_message("assistant").write(answer)

    else:
        st.warning("Could not extract enough readable text from the uploaded file.")

    # Clean up the temporary file (optional but good practice)
    # os.remove(file_path)