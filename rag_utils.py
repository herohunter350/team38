import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables (.env file)
load_dotenv()

# We need to make sure the key exists
if not os.environ.get("GOOGLE_API_KEY"):
    print("Warning: GOOGLE_API_KEY not found in .env file.")

# Directory to store our local vector database
CHROMA_DB_DIR = "./chroma_db"

def get_vector_store():
    """Initializes the embedding model and local Chroma vector store."""
    
    # 1. Embeddings (HuggingFace - Free/Local)
    # This model is small, extremely fast, and great for finding similar sentences.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. ChromaDB (Vector Store - Local)
    # This creates a SQLite-like database file in our CHROMA_DB_DIR
    vector_store = Chroma(
        collection_name="resume_chunks",
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_DIR
    )
    return vector_store

def create_resume_index(resume_text):
    """
    Takes the raw extracted text of the resume, splits it, forms vectors,
    and stores it in ChromaDB.
    """
    # 1. Wrap raw text in a Langchain Document object
    doc = Document(page_content=resume_text)
    
    # 2. Split the text into smaller chunks
    # Why? LLMs can only read so much at a time, and a full resume can be dense.
    # Chunking it guarantees our search retrieves specific, relevant blocks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # Approx 500 characters per chunk
        chunk_overlap=50    # Overlap so we don't accidentally cut a sentence in half
    )
    splits = text_splitter.split_documents([doc])
    
    # 3. Get vector store
    vector_store = get_vector_store()
    
    # 4. We want to delete old data before adding a new resume so they don't mix!
    try:
        vector_store.delete_collection()
        vector_store = get_vector_store() # Re-initialize the clean collection
    except Exception:
        pass # Collection might not exist yet if this is the first run
    
    # 5. Add documents to the DB (this step calls the HuggingFace model behind the scenes)
    vector_store.add_documents(documents=splits)
    
    print("✅ Resume successfully indexed into local vector database.")
    return vector_store

def get_rag_chain():
    """
    Sets up the Retrieval + LLM chain for questions/answers.
    """
    # 1. Initialize our LLM (Gemini 2.5 Flash - very fast, free tier)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3 # Low temperature = less creative / more factual accurate answers
    )
    
    # 2. Get our populated vector store to retrieve chunks from
    vector_store = get_vector_store()
    
    # We configure it to find the top 4 chunks most similar to our query
    retriever = vector_store.as_retriever(search_kwargs={"k": 4}) 
    
    # 3. Create the Prompt Template for the LLM
    system_prompt = (
        "You are an expert career counselor and technical resume analyzer.\n"
        "Use the provided context (which represents chunks of the user's resume) to answer the user's question.\n"
        "If you don't know the answer or the context doesn't contain the info, explicitly say 'I cannot find this information in your resume.'\n"
        "Never make up fake experience or skills for the user.\n\n"
        "--- RESUME CONTEXT ---\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 4. Chain it all together!
    # Stuff_documents_chain just takes all retrieved chunks and 'stuffs' them into our {context} variable
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

def evaluate_ats_match(resume_text, job_description):
    """
    Uses the Gemini LLM to compare the entire resume against a Job Description.
    Returns a score out of 100, missing keywords, and actionable feedback.
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.1 # Keep it strictly analytical
    )
    
    prompt = (
        "You are an expert ATS (Applicant Tracking System). "
        "Analyze the following Resume against the provided Job Description. "
        "Calculate a match score from 0 to 100 based on skills, experience, and keywords. "
        "Output your response strictly in the following Markdown format:\n\n"
        "### 📊 ATS Match Score: [Score]%\n\n"
        "**Missing Keywords:** [Comma separated list of critical missing skills]\n\n"
        "**Feedback:** [1-2 short sentences of actionable advice to improve the resume for this job]\n\n"
        "--- JOB DESCRIPTION ---\n"
        f"{job_description}\n\n"
        "--- RESUME ---\n"
        f"{resume_text}"
    )
    
    # Send the prompt to Gemini
    response = llm.invoke(prompt)
    
    # Return the text content of the AI's response
    return response.content
