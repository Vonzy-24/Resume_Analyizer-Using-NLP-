# app.py
import streamlit as st
import tempfile
import os
import re
from io import StringIO
from collections import Counter

# NLP
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PDF/DOCX parsing
import docx2txt
import fitz  # PyMuPDF

# --- load spaCy
@st.cache_resource
def load_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        # If not available, fallback; user must install model manually
        return spacy.blank("en")

nlp = load_spacy()

# --- basic skill list (expand this for your domain)
COMMON_SKILLS = [
    "python","pandas","numpy","sql","machine learning","deep learning","tensorflow",
    "pytorch","scikit-learn","data analysis","excel","power bi","tableau","nlp",
    "computer vision","git","docker","kubernetes","aws","azure","gcp","javascript",
    "react","node.js","rest api","spark","hadoop","matlab","c++","java"
]
# normalize skills
COMMON_SKILLS = [s.lower() for s in COMMON_SKILLS]

# --- helper parsers
def extract_text_from_pdf(file_path):
    text = []
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text.append(page.get_text())
        return "\n".join(text)
    except Exception:
        return ""

def extract_text_from_docx(file_path):
    try:
        return docx2txt.process(file_path) or ""
    except Exception:
        return ""

def clean_text(txt):
    if not txt:
        return ""
    txt = re.sub(r'\s+', ' ', txt)
    return txt.strip()

def extract_skills(text, skills_list=COMMON_SKILLS):
    if not text:
        return []
    text_low = text.lower()
    found = set()
    # exact/substring match
    for s in skills_list:
        if s in text_low:
            found.add(s)
    # fuzzy-ish: word token matches
    try:
        tokens = set([t.text.lower() for t in nlp(text) if not t.is_punct])
    except Exception:
        tokens = set()
    for s in skills_list:
        if " " not in s and s in tokens:
            found.add(s)
    return sorted(found)

# --- matching
def compute_skill_score(resume_skills, jd_skills):
    """Always returns (score: float, matched_list: list, missing_list: list)"""
    resume_skills = resume_skills or []
    jd_skills = jd_skills or []

    if not jd_skills:
        return 0.0, [], []

    matched = set(resume_skills) & set(jd_skills)
    score = len(matched) / len(jd_skills) if jd_skills else 0.0
    missing = set(jd_skills) - set(resume_skills)
    return float(score), sorted(matched), sorted(missing)

def semantic_similarity(texts):
    # texts: [resume_text, jd_text]
    try:
        if not texts or len(texts) != 2:
            return 0.0
        t0 = texts[0] or ""
        t1 = texts[1] or ""
        if not t0.strip() or not t1.strip():
            return 0.0
        vectorizer = TfidfVectorizer(stop_words='english').fit([t0, t1])
        vecs = vectorizer.transform([t0, t1])
        sim = cosine_similarity(vecs[0:1], vecs[1:2])[0][0]
        if not isinstance(sim, float):
            return float(sim)
        return sim
    except Exception:
        return 0.0

# --- Streamlit UI
st.set_page_config(page_title="AI Resume Analyzer - Prototype", layout="wide")
st.title("AI-based Resume Analyzer — Prototype")

with st.sidebar:
    st.header("Upload")
    uploaded_file = st.file_uploader("Upload resume (PDF/DOCX/TXT)", type=['pdf','docx','txt'])
    st.markdown("---")
    st.header("Job Description")
    jd_text = st.text_area("Paste job description here", height=300)
    st.markdown("---")
    analyze_btn = st.button("Analyze")

if analyze_btn:
    if not uploaded_file:
        st.error("Please upload a resume file.")
    elif not jd_text or not jd_text.strip():
        st.error("Please paste or input a job description.")
    else:
        # save file temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1])
        try:
            tfile.write(uploaded_file.getvalue())
        finally:
            tfile.close()

        ext = os.path.splitext(uploaded_file.name)[1].lower()
        if ext == ".pdf":
            resume_text = extract_text_from_pdf(tfile.name)
        elif ext == ".docx":
            resume_text = extract_text_from_docx(tfile.name)
        else:
            try:
                resume_text = uploaded_file.getvalue().decode('utf-8', errors='ignore')
            except Exception:
                resume_text = ""

        resume_text = clean_text(resume_text)
        jd_text_clean = clean_text(jd_text)

        if not resume_text.strip():
            st.warning("Could not extract text from resume. Try a text-based PDF or DOCX.")

        # Extract skills
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd_text_clean)

        # Scores
        skill_score, matched_skills, missing_skills = compute_skill_score(resume_skills, jd_skills)
        sem_sim = semantic_similarity([resume_text, jd_text_clean])

        # Weighted final score example
        final_score = (0.6 * skill_score) + (0.4 * sem_sim)  # tune weights
        # clamp and safety
        final_score = max(0.0, min(1.0, final_score))
        final_score_pct = int(round(final_score * 100))

        # Display results
        st.subheader(f"Fit Score: {final_score_pct} / 100")
        st.progress(final_score)
        st.write("### Skill match")
        st.write(f"JD skills found: {len(jd_skills)} — Matched: {len(matched_skills)}")
        st.write("**Matched skills:**", ", ".join(matched_skills) if matched_skills else "None")
        st.write("**Missing skills from JD:**", ", ".join(missing_skills) if missing_skills else "None")

        st.write("### Resume-extracted skills (sample)")
        st.write(", ".join(resume_skills[:50]) if resume_skills else "No skills found via basic matcher")

        st.write("### Semantic similarity (TF-IDF):")
        st.write(f"{sem_sim:.3f} (0-1 scale)")

        st.write("### Resume preview (first 1000 chars)")
        st.code(resume_text[:1000])

        # Simple suggestions
        st.write("### Suggestions")
        suggestions = []
        if final_score_pct < 50:
            suggestions.append("Improve resume to include more of the JD's core skills.")
            suggestions.append("Add explicit keywords (skills/tools) in a dedicated 'Skills' section.")
        else:
            suggestions.append("This resume matches several key skills — good fit!")
        for s in suggestions:
            st.write("- ", s)

        # cleanup
        try:
            os.remove(tfile.name)
        except Exception:
            pass
