import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from utils import clean_text

# --- Configuration ---
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "resume_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
# Produced by prepare_data.py from resume_data.csv
DATA_PATH = os.path.join("data", "resume_dataset.csv")


def train_and_save_model():
    """Loads data, trains the model, and saves the artifacts."""

    # --- Step 1: Load Dataset ---
    try:
        if not os.path.exists(DATA_PATH):
            print(f"❌ ERROR: Dataset not found at {DATA_PATH}")
            print("Run 'python prepare_data.py' first to generate it from resume_data.csv.")
            return

        print(f"Loading data from {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)

        TEXT_COLUMN_NAME  = "Resume"    # combined resume text column
        LABEL_COLUMN_NAME = "Category"  # job role label

        if df.empty or TEXT_COLUMN_NAME not in df.columns or LABEL_COLUMN_NAME not in df.columns:
            print(f"❌ ERROR: CSV must contain '{TEXT_COLUMN_NAME}' and '{LABEL_COLUMN_NAME}' columns.")
            print(f"Available columns: {df.columns.tolist()}")
            return

        texts  = df[TEXT_COLUMN_NAME].tolist()
        labels = df[LABEL_COLUMN_NAME].tolist()

        print(f"Data loaded successfully. Total samples: {len(texts)}")
        print(f"Unique job roles: {df[LABEL_COLUMN_NAME].nunique()}")

    except Exception as e:
        print(f"❌ An error occurred during data loading: {e}")
        return

    # --- Step 2: Preprocess Text ---
    print("Preprocessing training data (cleaning text)...")
    cleaned_texts = [clean_text(text) for text in texts]

    # --- Step 3: TF-IDF Vectorization ---
    print("Fitting TfidfVectorizer and converting text to vectors...")
    vectorizer = TfidfVectorizer(
        max_features=50000,   # keep top 50k terms by TF-IDF score
        ngram_range=(1, 2),   # unigrams + bigrams improve skill phrase matching
        sublinear_tf=True,    # apply log normalization to term frequencies
        min_df=2,             # ignore terms that appear in < 2 documents
    )
    X = vectorizer.fit_transform(cleaned_texts)

    # --- Step 4: Split data ---
    # Drop any classes that have only 1 sample (can't stratify them)
    from collections import Counter
    label_counts = Counter(labels)
    valid_indices = [i for i, lbl in enumerate(labels) if label_counts[lbl] >= 2]
    X_filtered = X[valid_indices]
    labels_filtered = [labels[i] for i in valid_indices]

    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered, labels_filtered,
        test_size=0.2, random_state=42, stratify=labels_filtered
    )
    print(f"Dataset split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.")

    # --- Step 5: Train Logistic Regression ---
    print("Training Logistic Regression model...")
    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        multi_class="auto",
        C=5.0,          # regularisation strength (higher = less regularisation)
        n_jobs=-1,      # use all CPU cores
    )
    model.fit(X_train, y_train)

    # --- Step 6: Evaluate ---
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n✅ Model Training Complete.")
    print(f"Accuracy on test set: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # --- Step 7: Save ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model,      MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"\n✅ Model saved to:      {MODEL_PATH}")
    print(f"✅ Vectorizer saved to: {VECTORIZER_PATH}")
    print("\n--- Next Steps ---")
    print("1. Re-run training: python model_training.py")
    print("2. Run the web app:  streamlit run app.py")


if __name__ == "__main__":
    train_and_save_model()

