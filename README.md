# 🧠 AI Resume Screening Using NLP

An AI-powered Resume Screening System built using **Python, Natural Language Processing (NLP), Machine Learning, and Flask**. The application automatically classifies uploaded resumes into different job categories such as Information Technology, HR, Finance, Healthcare, Engineering, etc.

---

## 📌 Project Overview

Recruiters often receive hundreds of resumes for a single job opening. Manually reviewing each resume is time-consuming and inefficient.

This project automates the resume screening process by applying NLP techniques to extract meaningful information from resumes and classify them into predefined job categories using Machine Learning.

---

## 🚀 Features

- Upload Resume in PDF format
- Extract text from PDF resumes
- Perform NLP-based text preprocessing
- Convert resume text into numerical features using TF-IDF
- Predict resume category using Machine Learning
- Display predicted job category on a web interface
- User-friendly Flask web application

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- Logistic Regression
- Random Forest
- Linear SVM
- Naive Bayes

### NLP
- NLTK
- Tokenization
- Stopword Removal
- Lemmatization
- Regular Expressions

### Libraries
- Pandas
- NumPy
- Joblib
- PDFPlumber
- PyPDF2

### Web Framework
- Flask

### Frontend
- HTML
- CSS
- Bootstrap

---

## 📂 Project Structure

```
AIResume/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── UpdatedResumeDataSet.csv
│   └── cleaned_resume_dataset.csv
│
├── models/
│   ├── resume_classifier.pkl
│   ├── tfidf_vectorizer.pkl
│   └── label_encoder.pkl
│
├── resumes/
│
├── src/
│   ├── dataset_analysis.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
│
├── static/
│   └── style.css
│
└── templates/
    └── index.html
```

---

## 📊 Dataset

Dataset contains **2484 resumes** belonging to **24 different job categories**.

Some categories include:

- Information Technology
- HR
- Finance
- Engineering
- Healthcare
- Banking
- Business Development
- Sales
- Consultant
- Arts
- Agriculture
- Aviation
- Designer
- Teacher

---

## ⚙️ Machine Learning Pipeline

### Step 1
Load Resume Dataset

↓

### Step 2
Data Cleaning

- Convert to lowercase
- Remove URLs
- Remove punctuation
- Remove numbers
- Remove extra spaces

↓

### Step 3
Natural Language Processing

- Tokenization
- Stopword Removal
- Lemmatization

↓

### Step 4
Feature Extraction

TF-IDF Vectorization

↓

### Step 5
Train Machine Learning Model

↓

### Step 6
Save Model

↓

### Step 7
Predict Resume Category

---

## 📈 Model Performance

Models Evaluated:

- Logistic Regression
- Naive Bayes
- Random Forest
- Linear SVM

Best Model Accuracy:

**≈75%** *(depends on preprocessing and train-test split)*

--

Create virtual environment

```bash
python -m venv venv
```

Activate virtual environment

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
python app.py
```

Open browser

```
http://127.0.0.1:5000/
```

---

## 📷 Screenshots

### Home Page

![home page (initial how page looks)](image.png)

---

### Prediction Result

![after prediction](image-1.png)

---

## 🎯 Future Improvements

- Resume Ranking
- Resume Score Prediction
- Skill Extraction
- Job Description Matching
- ATS Compatibility Score
- Multiple Resume Upload
- Deep Learning Models (BERT)
- Deployment on Render

---

## 👨‍💻 Author

**Gopireddy Harshavardhan Reddy**

📧 Email:
harshavardhanreddy0457@gmail.com

💻 GitHub:
https://github.com/g-harsha-vardhan-reddy

---
