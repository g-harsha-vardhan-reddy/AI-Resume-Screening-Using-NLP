
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# Download the required NLTK resources.
# These are needed for tokenization, stopwords and lemmatization.
for resource in ["stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)


# Load English stopwords.
stop_words = set(stopwords.words("english"))

# Initialize the WordNet lemmatizer.
lemmatizer = WordNetLemmatizer()


# Define one reusable text-cleaning function.
def clean_text(text):

    # Return an empty string for missing input.
    if pd.isna(text):
        return ""

    # Convert the input into lowercase text.
    text = str(text).lower()

    # Remove URLs and website links.
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove punctuation and special characters.
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove numerical digits.
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces.
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize the text into individual words.
    words = word_tokenize(text)

    # Remove stopwords and short words, then lemmatize.
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    # Join the processed words into a single string.
    return " ".join(words)


# Load the original resume dataset.
df = pd.read_csv("data/UpdatedResumeDataSet.csv")

# Select the correct resume text column.
target_col = "Resume_str" if "Resume_str" in df.columns else "Resume"

# Generate cleaned resume text.
df["Clean_Resume"] = df[target_col].apply(clean_text)

# Remove records with missing categories.
df = df.dropna(subset=["Category"])

# Remove records with empty cleaned resume text.
df = df[df["Clean_Resume"].str.strip() != ""]

# Save the processed dataset.
df.to_csv("data/cleaned_resume_dataset.csv", index=False)

# Display the final dataset information.
print("Preprocessing completed successfully!")
print("Final dataset shape:", df.shape)
print("Total categories:", df["Category"].nunique())
print("Missing cleaned resumes:", df["Clean_Resume"].isna().sum())
print("Empty cleaned resumes:", (df["Clean_Resume"].str.strip() == "").sum())
