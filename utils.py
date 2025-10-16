import re
import PyPDF2
import docx
import nltk
from nltk.corpus import stopwords

# --- NLTK Setup ---
# Download NLTK stopwords (only first time needed)
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))


def extract_text_from_pdf(file_path):
    """
    Extract text from a PDF file by reading page content.
    Returns: string
    """
    text = ""
    try:
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " " # Add a space between pages
    except Exception as e:
        print(f"Error reading PDF file {file_path}: {e}")
        return ""
    return text.strip()

def extract_text_from_docx(file_path):
    """
    Extract text from a DOCX file by joining paragraph texts.
    Returns: string
    """
    try:
        doc = docx.Document(file_path)
        # Join all paragraph texts with a space
        text = " ".join([para.text for para in doc.paragraphs])
        return text.strip()
    except Exception as e:
        print(f"Error reading DOCX file {file_path}: {e}")
        return ""

def clean_text(text):
    """
    Clean and preprocess the extracted text:
    1. Remove numbers.
    2. Remove punctuation/special characters.
    3. Convert to lowercase.
    4. Remove English stop words.
    Returns: string
    """
    # 1. Remove numbers
    text = re.sub(r'\d+', '', text)             
    # 2. Remove non-word characters (punctuation, etc.)
    text = re.sub(r'[^\w\s]', '', text)         
    # 3. Lowercase
    text = text.lower()                         
    # 4. Remove stop words
    cleaned_words = [word for word in text.split() if word not in stop_words and len(word) > 1]
    return " ".join(cleaned_words)
