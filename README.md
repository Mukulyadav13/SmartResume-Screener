# SmartResume-Screener

A lightweight NLP Resume & Job Description Matcher built with Python, Scikit-learn (TF-IDF + Cosine Similarity), NLTK, and Streamlit.

## Features
- Upload or paste a resume and a target job description
- Text cleaning and stop-word removal using NLTK
- Computes percentage match score via TF-IDF + Cosine Similarity
- Highlights matched and missing keywords to help tailor resumes

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
