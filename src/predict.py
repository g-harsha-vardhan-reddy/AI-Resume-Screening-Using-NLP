import os
import re
import joblib
import pdfplumber

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ==================================================
# 1. LOAD SAVED MODELS & ASSETS
# ==================================================
MODEL_PATH = "models/resume_classifier.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
FOLDER_PATH = "resumes"

print("Loading models...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
encoder = joblib.load(ENCODER_PATH)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================
def extract_text(pdf_path):
    """Extracts raw text from a PDF file page by page."""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def clean_text(text):
    """Cleans text by removing URLs, punctuation, digits, and short words."""
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs/Websites
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remove numbers/digits
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize text
    words = word_tokenize(text)
    
    # Lemmatize words (Removed pos="v" to preserve crucial technical nouns)
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]
    
    return " ".join(words)


# ==================================================
# 3. BATCH PREDICTION EXECUTION
# ==================================================
def main():
    print("\n==================================================")
    print(f"{'Resume File':<35} | {'Predicted Category':<20}")
    print("==================================================")

    # Verify the resumes folder exists
    if not os.path.exists(FOLDER_PATH):
        print(f"Error: The folder '{FOLDER_PATH}' does not exist.")
        return

    # Counter for processed files
    pdf_count = 0

    # Iterate through all files in the directory
    for filename in os.listdir(FOLDER_PATH):
        if filename.endswith(".pdf"):
            pdf_count += 1
            pdf_path = os.path.join(FOLDER_PATH, filename)
            
            try:
                # Extract and process text
                raw_text = extract_text(pdf_path)
                cleaned_text = clean_text(raw_text)
                
                # Check if text extraction was successful
                if not cleaned_text.strip():
                    print(f"{filename:<35} | [Error: No text extracted]")
                    continue
                
                # Vectorize and Predict
                resume_vector = vectorizer.transform([cleaned_text])
                prediction = model.predict(resume_vector)
                category = encoder.inverse_transform(prediction)
                
                # Print row
                print(f"{filename:<35} | {category[0]:<20}")
                
            except Exception as e:
                print(f"{filename:<35} | [Error: {str(e)}]")

    print("==================================================")
    if pdf_count == 0:
        print(f"No .pdf files found inside the '{FOLDER_PATH}' folder.")
    else:
        print(f"Process complete. Total files scanned: {pdf_count}")


if __name__ == "__main__":
    main()