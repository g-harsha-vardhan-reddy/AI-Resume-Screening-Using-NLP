
# Import operating system utilities.
import os

# Import JSON for saving evaluation results.
import json

# Import pandas for dataset handling.
import pandas as pd

# Import joblib for saving trained models.
import joblib

# Import TF-IDF for text feature extraction.
from sklearn.feature_extraction.text import TfidfVectorizer

# Import LabelEncoder for converting categories into numbers.
from sklearn.preprocessing import LabelEncoder

# Import functions for splitting datasets.
from sklearn.model_selection import train_test_split

# Import four machine learning algorithms.
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# Import evaluation metrics.
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Create the models directory if it does not exist.
os.makedirs("models", exist_ok=True)

# Create the results directory if it does not exist.
os.makedirs("results", exist_ok=True)


# ==================================================
# 1. LOAD CLEANED DATASET
# ==================================================

# Read the cleaned resume dataset.
df = pd.read_csv("data/cleaned_resume_dataset.csv")

# Remove records with missing resume text or category.
df = df.dropna(subset=["Clean_Resume", "Category"])

# Remove resumes containing only whitespace.
df = df[df["Clean_Resume"].astype(str).str.strip() != ""]

# Convert resume text into strings.
df["Clean_Resume"] = df["Clean_Resume"].astype(str)

# Display dataset information.
print("\n===== DATASET INFORMATION =====")
print("Total resumes:", len(df))
print("Total categories:", df["Category"].nunique())
print("\nCategory distribution:")
print(df["Category"].value_counts())


# ==================================================
# 2. PREPARE FEATURES AND LABELS
# ==================================================

# Store cleaned resume text as input features.
X = df["Clean_Resume"]

# Store job categories as target labels.
y = df["Category"]

# Initialize the label encoder.
encoder = LabelEncoder()

# Convert category names into numerical labels.
y = encoder.fit_transform(y)


# ==================================================
# 3. SPLIT DATASET
# ==================================================

# Separate 20% of data for final testing.
X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Separate 20% of development data for validation.
X_train, X_validation, y_train, y_validation = train_test_split(
    X_development,
    y_development,
    test_size=0.20,
    random_state=42,
    stratify=y_development
)

# Display split information.
print("\n===== DATA SPLIT =====")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_validation))
print("Testing samples:", len(X_test))


# ==================================================
# 4. TF-IDF FEATURE EXTRACTION
# ==================================================

# Initialize the TF-IDF vectorizer.
vectorizer = TfidfVectorizer(
    max_features=6000,
    ngram_range=(1, 3),
    min_df=3,
    sublinear_tf=True
)

# Learn vocabulary and IDF values using training data only.
X_train_vector = vectorizer.fit_transform(X_train)

# Transform validation data using the training vocabulary.
X_validation_vector = vectorizer.transform(X_validation)

# Display TF-IDF information.
print("\n===== TF-IDF INFORMATION =====")
print("Training feature shape:", X_train_vector.shape)
print("Validation feature shape:", X_validation_vector.shape)


# ==================================================
# 5. DEFINE MACHINE LEARNING MODELS
# ==================================================

# Create a dictionary containing four algorithms.
models = {

    # Logistic Regression classifier.
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    # Multinomial Naive Bayes classifier.
    "Naive Bayes": MultinomialNB(),

    # Linear Support Vector Machine classifier.
    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42
    ),

    # Random Forest classifier.
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}


# ==================================================
# 6. TRAIN AND COMPARE MODELS
# ==================================================

# Initialize the best model variables.
best_model_name = None
best_macro_f1 = -1
best_model = None

# Store model evaluation results.
results = []

# Iterate through all four algorithms.
for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    # Train the model using training data.
    model.fit(X_train_vector, y_train)

    # Predict categories for validation data.
    predictions = model.predict(X_validation_vector)

    # Calculate accuracy.
    accuracy = accuracy_score(y_validation, predictions)

    # Calculate weighted precision.
    precision = precision_score(
        y_validation,
        predictions,
        average="weighted",
        zero_division=0
    )

    # Calculate weighted recall.
    recall = recall_score(
        y_validation,
        predictions,
        average="weighted",
        zero_division=0
    )

    # Calculate macro F1-score.
    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
        zero_division=0
    )

    # Display evaluation metrics.
    print("Accuracy:", round(accuracy, 4))
    print("Weighted Precision:", round(precision, 4))
    print("Weighted Recall:", round(recall, 4))
    print("Macro F1-score:", round(macro_f1, 4))

    # Store evaluation results.
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Weighted Precision": precision,
        "Weighted Recall": recall,
        "Macro F1": macro_f1
    })

    # Select the model with the highest validation macro F1.
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model = model
        best_model_name = name


# ==================================================
# 7. DISPLAY MODEL COMPARISON
# ==================================================

# Convert results into a DataFrame.
results_df = pd.DataFrame(results)

# Sort models by macro F1-score.
results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

# Display model comparison.
print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))

# Save model comparison results.
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# Display selected model.
print("\n===== BEST MODEL =====")
print("Selected model:", best_model_name)
print("Validation Macro F1:", round(best_macro_f1, 4))


# ==================================================
# 8. REFIT SELECTED MODEL AND FINAL TEST
# ==================================================

# Initialize a fresh TF-IDF vectorizer.
final_vectorizer = TfidfVectorizer(
    max_features=6000,
    ngram_range=(1, 3),
    min_df=3,
    sublinear_tf=True
)

# Learn TF-IDF vocabulary from all development data.
X_development_vector = final_vectorizer.fit_transform(
    X_development
)

# Transform untouched test data.
X_test_vector = final_vectorizer.transform(X_test)

# Create a fresh copy of the selected algorithm.
final_model = best_model.__class__(
    **best_model.get_params()
)

# Train the final model on all development data.
final_model.fit(X_development_vector, y_development)

# Predict categories for the untouched test data.
test_predictions = final_model.predict(X_test_vector)


# ==================================================
# 9. FINAL MODEL EVALUATION
# ==================================================

# Calculate final test accuracy.
test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

# Calculate final weighted precision.
test_precision = precision_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

# Calculate final weighted recall.
test_recall = recall_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

# Calculate final macro F1-score.
test_macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

# Display final test metrics.
print("\n===== FINAL TEST RESULTS =====")
print("Selected model:", best_model_name)
print("Accuracy:", round(test_accuracy, 4))
print("Weighted Precision:", round(test_precision, 4))
print("Weighted Recall:", round(test_recall, 4))
print("Macro F1-score:", round(test_macro_f1, 4))

# Generate detailed classification report.
report = classification_report(
    y_test,
    test_predictions,
    labels=list(range(len(encoder.classes_))),
    target_names=encoder.classes_,
    zero_division=0
)

# Display classification report.
print("\n===== CLASSIFICATION REPORT =====")
print(report)

# Save classification report.
with open("results/classification_report.txt", "w") as file:
    file.write(report)

# Generate confusion matrix.
matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=list(range(len(encoder.classes_)))
)

# Convert confusion matrix into a DataFrame.
matrix_df = pd.DataFrame(
    matrix,
    index=encoder.classes_,
    columns=encoder.classes_
)

# Save confusion matrix.
matrix_df.to_csv("results/confusion_matrix.csv")


# ==================================================
# 10. SAVE FINAL MODEL COMPONENTS
# ==================================================

# Save the selected final classifier.
joblib.dump(
    final_model,
    "models/resume_classifier.pkl"
)

# Save the final TF-IDF vectorizer.
joblib.dump(
    final_vectorizer,
    "models/tfidf_vectorizer.pkl"
)

# Save the label encoder.
joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)

# Prepare final evaluation summary.
summary = {
    "selected_model": best_model_name,
    "validation_macro_f1": float(best_macro_f1),
    "test_accuracy": float(test_accuracy),
    "test_weighted_precision": float(test_precision),
    "test_weighted_recall": float(test_recall),
    "test_macro_f1": float(test_macro_f1),
    "total_categories": int(len(encoder.classes_)),
    "total_features": int(len(final_vectorizer.get_feature_names_out()))
}

# Save evaluation summary as JSON.
with open("results/evaluation_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

# Display completion message.
print("\n========================================")
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("========================================")

print("Selected model:", best_model_name)
print("Model saved successfully.")
print("Vectorizer saved successfully.")
print("Label encoder saved successfully.")
print("Evaluation results saved in results/")
