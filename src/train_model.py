import os
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC  # <-- Fixed: Added this back!
from sklearn.calibration import CalibratedClassifierCV  # <-- Fixed: Added this too!
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report

# Ensure directories exist
os.makedirs("models", exist_ok=True)

# 1. Load Dataset
df = pd.read_csv("data/cleaned_resume_dataset.csv")

print("===== Missing Values =====")
print(df.isnull().sum())

# Remove rows with missing values
df = df.dropna(subset=["Clean_Resume", "Category"])

# Convert to string
df["Clean_Resume"] = df["Clean_Resume"].astype(str)

print("\n===== Dataset Shape =====")
print(df.shape)

# 2. Features & Labels
X = df["Clean_Resume"]
y = df["Category"]

# 3. TF-IDF Feature Extraction
vectorizer = TfidfVectorizer(
    max_features = 6000,
    ngram_range=(1, 3), # Crucial for keeping "information engineering" paired
    min_df=3,
    sublinear_tf=True,
)

X = vectorizer.fit_transform(X)

# 4. Label Encoding
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y # Keeps distribution identical across sets
)

print("\nTraining Samples :", X_train.shape)
print("Testing Samples  :", X_test.shape)

# 6. Machine Learning Models
base_svm = LinearSVC(C=1.0, random_state=42, class_weight='balanced')

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Naive Bayes": MultinomialNB(),
    
    # Fast Linear SVM that safely supports probability scoring
    "Linear SVM": CalibratedClassifierCV(estimator=base_svm, method='sigmoid', cv=5),
    
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced'
    )
}

best_model = None
best_accuracy = 0
best_model_name = ""

# 7. Train & Evaluate
for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Model : {name}")
    print("=" * 60)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_test if accuracy == 1.0 else predictions, zero_division=0))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# 8. Save Best Model and Assets
joblib.dump(best_model, "models/resume_classifier.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

# Final Result
print("\n" + "=" * 60)
print("BEST MODEL SELECTED")
print("=" * 60)
print(f"Model Name : {best_model_name}")
print(f"Accuracy   : {best_accuracy:.4f}")

print("\n✅ Best model saved successfully to 'models/resume_classifier.pkl'!")
print("✅ TF-IDF Vectorizer saved successfully to 'models/tfidf_vectorizer.pkl'!")
print("✅ Label Encoder saved successfully to 'models/label_encoder.pkl'!")