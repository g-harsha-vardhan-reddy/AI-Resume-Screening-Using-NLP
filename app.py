from flask import Flask, render_template, request
import os
import re
import pdfplumber
import joblib

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ==========================================
# Flask App Configuration
# ==========================================
app = Flask(__name__)

UPLOAD_FOLDER = "resumes"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # Safety check to ensure folder exists

# ==========================================
# Load Saved ML Components
# ==========================================
model = joblib.load("models/resume_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
encoder = joblib.load("models/label_encoder.pkl")

print("\n===================================")
print("Loaded Model:", type(model))
print("===================================\n")

# ==========================================
# NLP Components
# ==========================================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ==========================================
# Extract Text from PDF
# ==========================================
def extract_text(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print("PDF Error:", e)
    return text

# ==========================================
# Clean Resume Text (PERFECTLY MATCHED)
# ==========================================
def clean_text(text):
    if text is None:
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenize
    words = word_tokenize(text)

    # Remove stopwords + lemmatize (FIXED: Removed pos="v")
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(words)

# ==========================================
# Home Page
# ==========================================
@app.route("/")
def home():
    return render_template("index.html")

# ==========================================
# Predict Resume Category
# ==========================================
@app.route("/predict", methods=["POST"])
def predict():
    if "resume" not in request.files:
        return "No file uploaded."

    file = request.files["resume"]

    if file.filename == '':
        return "No file selected."

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Extract Resume
    resume = extract_text(filepath)

    print("\n========== Extracted Resume ==========")
    print(resume[:500])

    # Clean Resume
    clean_resume = clean_text(resume)

    print("\n========== Clean Resume ==========")
    print(clean_resume[:500])

    # Convert to TF-IDF
    vector = vectorizer.transform([clean_resume])

    # Prediction
    prediction = model.predict(vector)
    category = encoder.inverse_transform(prediction)

    print("\n========== Prediction ==========")
    print("Encoded :", prediction)
    print("Decoded :", category[0])
    print("================================\n")

    # Clean up the file after processing to save disk space
    try:
        os.remove(filepath)
    except Exception as e:
        print("Error deleting file:", e)

    return render_template(
        "index.html",
        prediction=category[0]
    )

# ==========================================
# Run App
# ==========================================
if __name__ == "__main__":
    app.run(debug=True)