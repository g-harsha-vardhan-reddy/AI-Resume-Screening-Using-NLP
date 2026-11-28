
# Import Flask components for creating the web application.
from flask import Flask, render_template, request

# Import utilities for file handling and text processing.
import os
import re
import uuid
import nltk
import pdfplumber
import joblib

# Import secure filename handling from Werkzeug.
from werkzeug.utils import secure_filename

# Import NLTK components for resume preprocessing.
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Get the absolute path of the project directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define the folder where uploaded resumes will be temporarily stored.
UPLOAD_FOLDER = os.path.join(BASE_DIR, "resumes")

# Define the folder containing the trained ML models.
MODEL_FOLDER = os.path.join(BASE_DIR, "models")

# Define the maximum permitted upload size as 10 MB.
MAX_FILE_SIZE = 10 * 1024 * 1024

# Define the allowed file extension.
ALLOWED_EXTENSIONS = {"pdf"}

# Create the Flask application.
app = Flask(__name__)

# Configure the upload folder.
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Configure Flask's maximum request size.
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# Create the upload folder if it does not already exist.
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Check whether all required NLTK resources are installed.
def check_nltk_resources():
    # Define possible paths for each NLTK resource.
    resources = {
        "stopwords": ["corpora/stopwords", "corpora/stopwords.zip"],
        "punkt": ["tokenizers/punkt", "tokenizers/punkt.zip"],
        "punkt_tab": ["tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"],
        "wordnet": ["corpora/wordnet", "corpora/wordnet.zip"]
    }

    # Store the names of resources that are missing.
    missing_resources = []

    # Check every required resource.
    for resource_name, resource_paths in resources.items():
        # Initially assume the resource is missing.
        resource_found = False

        # Check each possible resource path.
        for resource_path in resource_paths:
            try:
                # Search for the resource in NLTK data directories.
                nltk.data.find(resource_path)

                # Mark the resource as available.
                resource_found = True

                # Stop checking alternative paths.
                break

            except LookupError:
                # Continue checking the next possible path.
                continue

        # Add the resource name if no path was found.
        if not resource_found:
            missing_resources.append(resource_name)

    # Stop application startup if resources are missing.
    if missing_resources:
        raise RuntimeError(
            "Missing NLTK resources: "
            + ", ".join(missing_resources)
            + ". Install them using python -m nltk.downloader "
            + " ".join(missing_resources)
        )


# Verify NLTK resources before initializing preprocessing.
check_nltk_resources()

# Load English stopwords.
stop_words = set(stopwords.words("english"))

# Initialize the WordNet lemmatizer.
lemmatizer = WordNetLemmatizer()


# Load the trained machine learning components.
def load_ml_components():
    # Define the model file paths.
    model_path = os.path.join(MODEL_FOLDER, "resume_classifier.pkl")
    vectorizer_path = os.path.join(MODEL_FOLDER, "tfidf_vectorizer.pkl")
    encoder_path = os.path.join(MODEL_FOLDER, "label_encoder.pkl")

    # Check whether all three files exist.
    for file_path in [model_path, vectorizer_path, encoder_path]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    # Load the trained classifier.
    loaded_model = joblib.load(model_path)

    # Load the trained TF-IDF vectorizer.
    loaded_vectorizer = joblib.load(vectorizer_path)

    # Load the label encoder.
    loaded_encoder = joblib.load(encoder_path)

    # Verify that the classifier supports probability predictions.
    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError("The trained model does not support predict_proba.")

    # Return all loaded components.
    return loaded_model, loaded_vectorizer, loaded_encoder


# Initialize the trained ML components once when the app starts.
model, vectorizer, encoder = load_ml_components()


# Check whether the uploaded file has an allowed extension.
def allowed_file(filename):
    # Reject filenames without an extension.
    if "." not in filename:
        return False

    # Extract and normalize the file extension.
    extension = filename.rsplit(".", 1)[1].lower()

    # Return whether the extension is allowed.
    return extension in ALLOWED_EXTENSIONS


# Extract readable text from a PDF resume.
def extract_text(pdf_path):
    # Store the extracted text from all pages.
    extracted_text = []

    # Open the PDF document.
    with pdfplumber.open(pdf_path) as pdf:

        # Process each page in the document.
        for page in pdf.pages:

            # Extract text from the current page.
            page_text = page.extract_text()

            # Add the text if the page contains readable content.
            if page_text:
                extracted_text.append(page_text)

    # Combine text from all pages.
    return "\n".join(extracted_text)


# Clean resume text using the same preprocessing approach as Stage 2.
def clean_text(text):
    # Return an empty string when no text is provided.
    if text is None:
        return ""

    # Convert all text to lowercase.
    text = str(text).lower()

    # Remove URLs from the resume.
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove punctuation while preserving words and spaces.
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove numeric characters.
    text = re.sub(r"\d+", "", text)

    # Replace multiple spaces with a single space.
    text = re.sub(r"\s+", " ", text).strip()

    # Split the text into individual tokens.
    words = word_tokenize(text)

    # Remove stopwords and lemmatize the remaining words.
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    # Return the cleaned resume text.
    return " ".join(words)


# Generate a category prediction and top three confidence scores.
def predict_resume(resume_text):
    # Clean the extracted resume text.
    cleaned_resume = clean_text(resume_text)

    # Reject resumes that contain no useful text after preprocessing.
    if not cleaned_resume.strip():
        raise ValueError("The resume does not contain enough readable text.")

    # Convert the cleaned text into TF-IDF features.
    resume_vector = vectorizer.transform([cleaned_resume])

    # Predict the encoded job category.
    predicted_encoded = model.predict(resume_vector)[0]

    # Convert the encoded category into its original label.
    predicted_category = encoder.inverse_transform(
        [predicted_encoded]
    )[0]

    # Get the probability of each category.
    probabilities = model.predict_proba(resume_vector)[0]

    # Get the encoded class labels corresponding to the probabilities.
    class_labels = model.classes_

    # Sort category indexes by probability in descending order.
    sorted_indexes = probabilities.argsort()[::-1]

    # Store the three highest category predictions.
    top_predictions = []

    # Process at most the top three categories.
    for index in sorted_indexes[:3]:

        # Convert the encoded class into its original category name.
        category = encoder.inverse_transform(
            [int(class_labels[index])]
        )[0]

        # Convert the probability into a percentage.
        confidence = round(float(probabilities[index]) * 100, 2)

        # Add the category and confidence to the result list.
        top_predictions.append({
            "category": category,
            "confidence": confidence
        })

    # Return the main prediction and top three results.
    return predicted_category, top_predictions


# Display the home page.
@app.route("/")
def home():
    # Render the resume upload page.
    return render_template("index.html")


# Handle resume uploads and generate predictions.
@app.route("/predict", methods=["POST"])
def predict():

    # Check whether the resume field exists in the submitted form.
    if "resume" not in request.files:
        return render_template(
            "index.html",
            error="No resume file was uploaded."
        )

    # Get the uploaded file.
    file = request.files["resume"]

    # Check whether the user selected a file.
    if not file or file.filename == "":
        return render_template(
            "index.html",
            error="Please select a PDF resume."
        )

    # Validate the file extension.
    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Invalid file type. Please upload a PDF file."
        )

    # Read the original filename safely.
    original_filename = secure_filename(file.filename)

    # Reject filenames that become empty after sanitization.
    if not original_filename:
        return render_template(
            "index.html",
            error="Invalid filename. Please rename your PDF and try again."
        )

    # Generate a unique filename to avoid overwriting other uploads.
    unique_filename = f"{uuid.uuid4().hex}.pdf"

    # Construct the temporary file path.
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        # Save the uploaded PDF temporarily.
        file.save(filepath)

        # Check the actual uploaded file size.
        file_size = os.path.getsize(filepath)

        # Reject files larger than the permitted size.
        if file_size > MAX_FILE_SIZE:
            raise ValueError("The PDF exceeds the maximum allowed size of 10 MB.")

        # Extract readable text from the uploaded PDF.
        resume_text = extract_text(filepath)

        # Reject PDFs that contain no extractable text.
        if not resume_text.strip():
            raise ValueError(
                "No readable text found. Scanned PDFs are not supported yet."
            )

        # Generate the category prediction and top three results.
        prediction, top_predictions = predict_resume(resume_text)

        # Display the results on the home page.
        return render_template(
            "index.html",
            prediction=prediction,
            top_predictions=top_predictions,
            filename=original_filename
        )

    except ValueError as error:
        # Display validation and processing errors.
        return render_template(
            "index.html",
            error=str(error)
        )

    except Exception:
        # Print the detailed error in the terminal for debugging.
        app.logger.exception("Resume processing failed.")

        # Display a user-friendly error message.
        return render_template(
            "index.html",
            error="Something went wrong while processing the resume. Please try again."
        )

    finally:
        # Delete the temporary uploaded file after processing.
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                app.logger.exception("Could not delete temporary resume file.")


# Handle files that exceed Flask's configured upload limit.
@app.errorhandler(413)
def file_too_large(error):
    # Display an appropriate message for oversized uploads.
    return render_template(
        "index.html",
        error="File too large. Please upload a PDF smaller than 10 MB."
    ), 413


# Start the Flask development server.
if __name__ == "__main__":

    # Run the application locally in debug mode.
    app.run(host="127.0.0.1", port=5000, debug=True)
