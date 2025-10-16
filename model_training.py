import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from utils import clean_text 

# --- Configuration ---
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "resume_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
# Assuming the CSV is located in team38/data/
DATA_PATH = os.path.join("data", "resume_dataset.csv") 


def train_and_save_model():
    """Loads data, trains the model, and saves the artifacts."""
    
    # --- Step 1: Load Real Dataset ---
    try:
        if not os.path.exists(DATA_PATH):
            print(f"❌ ERROR: Dataset not found at {DATA_PATH}")
            print("Please ensure 'resume_dataset.csv' is in the 'data/' folder.")
            return

        print(f"Loading data from {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)
        
        # Basic validation
        # --- MANDATORY CHANGE: MATCH CSV COLUMN NAMES ---
        TEXT_COLUMN_NAME = 'Resume'     # <-- UPDATED: Matches the 'Resume' column in your CSV
        LABEL_COLUMN_NAME = 'Category'  # <-- UPDATED: Matches the 'Category' column in your CSV
        # -----------------------------------------------

        if df.empty or TEXT_COLUMN_NAME not in df.columns or LABEL_COLUMN_NAME not in df.columns:
             print(f"❌ ERROR: CSV must contain '{TEXT_COLUMN_NAME}' and '{LABEL_COLUMN_NAME}' columns and not be empty.")
             print(f"Available columns: {df.columns.tolist()}")
             return
        
        # --- COLUMN SEPARATION / EXTRACTION ---
        texts = df[TEXT_COLUMN_NAME].tolist()
        labels = df[LABEL_COLUMN_NAME].tolist()
        # ------------------------------------
        
        print(f"Data loaded successfully. Total samples: {len(texts)}")
        print(f"Unique domains: {df[LABEL_COLUMN_NAME].nunique()}")

    except Exception as e:
        print(f"❌ An error occurred during data loading: {e}")
        return


    # --- Step 2: Preprocess Text ---
    print("Preprocessing training data (cleaning text)...")
    cleaned_texts = [clean_text(text) for text in texts]


    # --- Step 3: Convert text to vectors (Feature Extraction) ---
    print("Fitting CountVectorizer and converting text to vectors...")
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(cleaned_texts)


    # --- Step 4: Split data ---
    # Use 20% of data for testing, stratify ensures balanced classes in train/test splits
    # Stratify is crucial for skewed classification datasets
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)
    
    # Use .shape[0] for sparse matrices
    print(f"Dataset split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.")


    # --- Step 5: Train model ---
    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)


    # --- Step 6: Evaluate ---
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✅ Model Training Complete.")
    print(f"Accuracy on test set: {accuracy:.4f}")
    print("\nClassification Report (detailed performance breakdown):")
    print(classification_report(y_test, y_pred, zero_division=0)) # zero_division=0 handles cases where a class has no predictions


    # --- Step 7: Save model and vectorizer in correct folder ---
    os.makedirs(MODEL_DIR, exist_ok=True)  # ensures 'models/' folder exists

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"\n✅ Model saved to: {MODEL_PATH}")
    print(f"✅ Vectorizer saved to: {VECTORIZER_PATH}")

    print("\n--- Next Steps ---")
    print("1. Re-run training: python model_training.py")
    print("2. Run the web app: streamlit run app.py")

if __name__ == '__main__':
    train_and_save_model()
