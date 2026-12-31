import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "the", "and", "is", "in", "to", "of", "for", "with", "on", "a", "an",
    "as", "at", "by", "from", "or", "that", "this", "are", "be", "will"
}


def clean_tokens(text):
    words = re.findall(r"[a-zA-Z0-9+#.]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def compute_match(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100
    res_set = set(clean_tokens(resume_text))
    jd_set = set(clean_tokens(jd_text))
    matched = sorted(res_set & jd_set)
    missing = sorted(jd_set - res_set)
    return round(score, 2), matched, missing


st.set_page_config(page_title="SmartResume Screener", layout="centered")
st.title("SmartResume Screener")

pdf_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
resume_input = st.text_area("Or paste resume text:", height=150)
jd_input = st.text_area("Paste Job Description:", height=150)

if pdf_file:
    reader = PdfReader(pdf_file)
    resume_input = "\n".join(p.extract_text() or "" for p in reader.pages)

if st.button("Analyze Match") and resume_input.strip() and jd_input.strip():
    score, matched, missing = compute_match(resume_input, jd_input)
    st.metric("Match Score", f"{score}%")
    st.write("**Matched Keywords:**", ", ".join(matched[:25]) or "None")
    st.write("**Missing Keywords:**", ", ".join(missing[:25]) or "None")
