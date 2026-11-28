
# Import argparse to accept a PDF file path from the terminal.
import argparse

# Import os to check file paths and file sizes.
import os

# Import re to clean extracted resume text.
import re

# Import sys to return appropriate exit codes.
import sys

# Import joblib to load the trained machine learning files.
import joblib

# Import pdfplumber to extract text from PDF documents.
import pdfplumber

# Import NLTK for resume text preprocessing.
import nltk

# Import NLTK stopwords.
from nltk.corpus import stopwords

# Import NLTK word tokenizer.
from nltk.tokenize import word_tokenize

# Import WordNet lemmatizer.
from nltk.stem import WordNetLemmatizer


# Set the project root directory.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Set the directory containing trained model files.
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Set the maximum permitted PDF size to 10 MB.
MAX_FILE_SIZE = 10 * 1024 * 1024

# Define the saved model file paths.
MODEL_PATH = os.path.join(MODEL_DIR, "resume_classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


# Check whether the required NLTK resources are available.
def check_nltk_resources():
    """Check whether all required NLTK resources are installed."""

    required_resources = {
        "stopwords": ["corpora/stopwords", "corpora/stopwords.zip"],
        "punkt": ["tokenizers/punkt", "tokenizers/punkt.zip"],
        "punkt_tab": ["tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"],
        "wordnet": ["corpora/wordnet", "corpora/wordnet.zip"]
    }

    missing_resources = []

    for resource_name, resource_paths in required_resources.items():
        resource_found = False

        for resource_path in resource_paths:
            try:
                nltk.data.find(resource_path)
                resource_found = True
                break
            except LookupError:
                continue

        if not resource_found:
            missing_resources.append(resource_name)

    if missing_resources:
        raise RuntimeError(
            "Missing NLTK resources: "
            + ", ".join(missing_resources)
            + ". Run: python -m nltk.downloader "
            + " ".join(missing_resources)
        )


# Load the trained model, vectorizer and label encoder.
def load_model_files():

    # Check whether all three model files exist.
    required_files = [
        MODEL_PATH,
        VECTORIZER_PATH,
        ENCODER_PATH,
    ]

    # Find missing model files.
    missing_files = [
        path for path in required_files if not os.path.exists(path)
    ]

    # Stop if any required file is missing.
    if missing_files:
        raise FileNotFoundError(
            "Required model files are missing: "
            + ", ".join(missing_files)
        )

    # Load the trained Random Forest classifier.
    model = joblib.load(MODEL_PATH)

    # Load the trained TF-IDF vectorizer.
    vectorizer = joblib.load(VECTORIZER_PATH)

    # Load the category label encoder.
    encoder = joblib.load(ENCODER_PATH)

    # Ensure that the model supports probability predictions.
    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "The selected model does not support predict_proba()."
        )

    # Return all three loaded objects.
    return model, vectorizer, encoder


# Initialize the English stopwords and lemmatizer.
def initialize_preprocessing():

    # Load English stopwords.
    stop_words = set(stopwords.words("english"))

    # Create a WordNet lemmatizer.
    lemmatizer = WordNetLemmatizer()

    # Return both preprocessing objects.
    return stop_words, lemmatizer


# Extract text from all readable pages of a PDF.
def extract_text(pdf_path):

    # Create an empty string to store extracted text.
    extracted_text = ""

    # Open the PDF document safely.
    with pdfplumber.open(pdf_path) as pdf:

        # Process every page in the PDF.
        for page_number, page in enumerate(pdf.pages, start=1):

            # Extract text from the current page.
            page_text = page.extract_text()

            # Add extracted text when available.
            if page_text:
                extracted_text += page_text + "\n"

    # Return the complete extracted text.
    return extracted_text


# Clean resume text using the training preprocessing logic.
def clean_text(text, stop_words, lemmatizer):

    # Return an empty string if the input is missing.
    if text is None:
        return ""

    # Convert all text into lowercase.
    text = str(text).lower()

    # Remove URLs from the text.
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Replace punctuation and special characters with spaces.
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove numeric digits.
    text = re.sub(r"\d+", "", text)

    # Replace repeated whitespace with a single space.
    text = re.sub(r"\s+", " ", text).strip()

    # Split the text into individual words.
    words = word_tokenize(text)

    # Remove stopwords and short words, then apply lemmatization.
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    # Join the cleaned words into one string.
    return " ".join(words)


# Predict the resume category and return the top three predictions.
def predict_resume(pdf_path, model, vectorizer, encoder,
                   stop_words, lemmatizer):

    # Check whether the supplied file exists.
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError("The specified PDF file does not exist.")

    # Check whether the file has a PDF extension.
    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    # Check the PDF file size.
    if os.path.getsize(pdf_path) > MAX_FILE_SIZE:
        raise ValueError("PDF file exceeds the 10 MB size limit.")

    # Extract the text from the PDF.
    resume_text = extract_text(pdf_path)

    # Check whether the PDF contains extractable text.
    if not resume_text.strip():
        raise ValueError(
            "No readable text found. This may be a scanned PDF. "
            "OCR support is not included in this stage."
        )

    # Clean the extracted resume text.
    cleaned_resume = clean_text(
        resume_text,
        stop_words,
        lemmatizer
    )

    # Check whether preprocessing produced usable text.
    if not cleaned_resume.strip():
        raise ValueError(
            "The resume contains no usable text after preprocessing."
        )

    # Convert cleaned resume text into TF-IDF features.
    resume_vector = vectorizer.transform([cleaned_resume])

    # Predict the encoded resume category.
    prediction = model.predict(resume_vector)

    # Convert the encoded prediction into its original category name.
    predicted_category = encoder.inverse_transform(
        prediction
    )[0]

    # Obtain the probability scores for every model class.
    probabilities = model.predict_proba(resume_vector)[0]

    # Pair each probability with its encoded class.
    class_probabilities = list(
        zip(model.classes_, probabilities)
    )

    # Sort the predictions from highest to lowest probability.
    class_probabilities.sort(
        key=lambda item: item[1],
        reverse=True
    )

    # Keep the three highest-scoring categories.
    top_predictions = class_probabilities[:3]

    # Convert encoded categories into their original names.
    top_predictions = [
        {
            "category": encoder.inverse_transform(
                [int(class_index)]
            )[0],
            "confidence": float(probability) * 100
        }
        for class_index, probability in top_predictions
    ]

    # Return the main prediction and top three results.
    return predicted_category, top_predictions


# Define the main program.
def main():

    # Create a command-line argument parser.
    parser = argparse.ArgumentParser(
        description="Predict a resume category using the trained NLP model."
    )

    # Add an argument for the PDF resume path.
    parser.add_argument(
        "pdf_path",
        help="Path to the PDF resume."
    )

    # Read the command-line arguments.
    args = parser.parse_args()

    # Resolve the supplied path to an absolute path.
    pdf_path = os.path.abspath(args.pdf_path)

    # Display the prediction application heading.
    print("\n========================================")
    print("       AI RESUME PREDICTION ENGINE")
    print("========================================")

    # Load all saved model files.
    model, vectorizer, encoder = load_model_files()

    # Initialize the preprocessing objects.
    stop_words, lemmatizer = initialize_preprocessing()

    # Display the PDF being processed.
    print("\nProcessing:", os.path.basename(pdf_path))

    # Run the prediction engine.
    category, top_predictions = predict_resume(
        pdf_path,
        model,
        vectorizer,
        encoder,
        stop_words,
        lemmatizer
    )

    # Display the final predicted category.
    print("\n===== PREDICTION RESULT =====")
    print("Predicted Category:", category)

    # Display the top three category scores.
    print("\n===== TOP 3 PREDICTIONS =====")

    # Print each category and its estimated score.
    for rank, result in enumerate(top_predictions, start=1):
        print(
            f"{rank}. {result['category']} - "
            f"{result['confidence']:.2f}%"
        )

    # Display a completion message.
    print("\nPrediction completed successfully!")


# Run the main program only when this file is executed directly.
if __name__ == "__main__":

    # Check required NLTK resources before starting.
    try:
        check_nltk_resources()

        # Execute the prediction program.
        main()

    # Handle expected file, PDF and preprocessing errors.
    except Exception as error:
        print("\nERROR:", error)
        sys.exit(1)
