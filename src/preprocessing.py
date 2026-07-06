import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Load stop words and lemmatizer
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ==================================================
# 1. CLEANING FUNCTION (Matches predict.py perfectly)
# ==================================================
def clean_text(text):
    if pd.isna(text):
        return ""

    # Convert to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', ' ', text)

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenization
    words = word_tokenize(text)

    # Stop words + Lemmatization (CRITICAL: Removed pos="v" to save technical nouns)
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(words)


# ==================================================
# 2. LOAD & PROCESS DATASET
# ==================================================
print("Loading dataset...")
df = pd.read_csv("data/UpdatedResumeDataSet.csv")

# Kaggle's 'UpdatedResumeDataSet.csv' usually uses the column name 'Resume'
# This check ensures it handles either 'Resume' or 'Resume_str' without crashing
target_col = "Resume_str" if "Resume_str" in df.columns else "Resume"

print(f"Preprocessing text from column: '{target_col}'...")
df["Clean_Resume"] = df[target_col].apply(clean_text)

# Display sample results
print("\n=== Sample Preprocessing Results ===")
print(df[[target_col, "Clean_Resume"]].head())

# Save cleaned dataset
df.to_csv("data/cleaned_resume_dataset.csv", index=False)
print("\n✅ Cleaned dataset saved successfully to 'data/cleaned_resume_dataset.csv'!")