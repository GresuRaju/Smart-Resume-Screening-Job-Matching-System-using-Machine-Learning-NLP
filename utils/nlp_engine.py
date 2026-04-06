"""
nlp_engine.py — Core NLP logic
- Skill extraction
- TF-IDF cosine similarity (pure Python + scikit-learn)
- ATS score calculation
- Candidate scoring pipeline
"""

import re
import math
from collections import Counter

# ── Skill Vocabulary ──────────────────────────────────────────────────────────
SKILL_LIST = [
    # Programming
    "python", "java", "javascript", "typescript", "c++", "c#", "golang", "rust", "scala",
    "r programming", "matlab", "sql", "bash", "shell scripting",
    # ML / DL Frameworks
    "machine learning", "ml", "deep learning", "nlp", "natural language processing",
    "scikit-learn", "tensorflow", "pytorch", "keras", "xgboost", "lightgbm", "catboost",
    "huggingface", "transformers", "bert", "gpt", "llm", "generative ai",
    # NLP specific
    "tfidf", "tf-idf", "word2vec", "fasttext", "embeddings", "word embeddings",
    "text classification", "named entity recognition", "ner", "sentiment analysis",
    "tokenization", "lemmatization", "spacy", "nltk", "gensim",
    # Data
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    "data analysis", "data science", "statistics", "feature engineering",
    # MLOps / Deployment
    "docker", "kubernetes", "mlflow", "airflow", "fastapi", "flask", "django",
    "rest api", "rest", "api", "microservices",
    # Cloud
    "aws", "gcp", "azure", "cloud", "s3", "ec2", "sagemaker", "vertex ai",
    # Tools
    "git", "github", "ci/cd", "linux", "jupyter",
    # Soft skills
    "communication", "teamwork", "problem-solving", "leadership", "attention to detail",
    # Data Engineering
    "spark", "kafka", "airflow", "hadoop", "bigquery", "postgresql", "mongodb",
]


def preprocess(text: str) -> list:
    """Lowercase, remove punctuation, tokenize."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1]


def extract_skills(text: str) -> list:
    """Return list of skills found in text."""
    text_lower = text.lower()
    found = []
    for skill in SKILL_LIST:
        # Use word boundary for single words, substring for multi-word
        if " " in skill:
            if skill in text_lower:
                found.append(skill)
        else:
            if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
                found.append(skill)
    return found


def tfidf_cosine_similarity(doc_a: str, doc_b: str) -> float:
    """
    Compute TF-IDF cosine similarity between two documents.
    Pure Python implementation (no external deps needed).
    Falls back to scikit-learn if available for accuracy.
    """
    # Try scikit-learn first
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vect = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf = vect.fit_transform([doc_a, doc_b])
        score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        return float(score)
    except ImportError:
        pass

    # Pure Python fallback
    tokens_a = preprocess(doc_a)
    tokens_b = preprocess(doc_b)
    vocab = list(set(tokens_a + tokens_b))

    def tf(tokens, word):
        count = tokens.count(word)
        return count / len(tokens) if tokens else 0

    def idf(word):
        n_docs = 2
        df = sum(1 for tokens in [tokens_a, tokens_b] if word in tokens)
        return math.log((n_docs + 1) / (df + 1)) + 1

    def tfidf_vec(tokens):
        return [tf(tokens, w) * idf(w) for w in vocab]

    vec_a = tfidf_vec(tokens_a)
    vec_b = tfidf_vec(tokens_b)

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a ** 2 for a in vec_a))
    mag_b = math.sqrt(sum(b ** 2 for b in vec_b))

    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def calc_ats_score(resume_text: str, jd_text: str, fresher_mode: bool = False) -> dict:
    """
    Calculate ATS score and criteria checklist.

    Args:
        resume_text: Raw resume text
        jd_text: Job description text
        fresher_mode: If True, replaces experience check with internship/project check
                      and reweights scoring to not penalize 0 experience

    Returns:
        dict with keys: ats_score (int), criteria (list of dicts)
    """
    jd_skills = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)
    matched = [s for s in resume_skills if s in jd_skills]

    keyword_ratio = len(matched) / len(jd_skills) if jd_skills else 0

    # Detect experience years
    exp_match = re.search(r'(\d+)\s*\+?\s*year', resume_text.lower())
    exp_years = int(exp_match.group(1)) if exp_match else 0

    # Detect internship / projects (for fresher mode)
    has_internship = bool(re.search(
        r'intern|internship|trainee|apprentice', resume_text, re.IGNORECASE
    ))
    has_projects = bool(re.search(
        r'project|built|developed|implemented|created|designed',
        resume_text, re.IGNORECASE
    ))

    # Word count
    word_count = len(resume_text.split())

    # ── Build criteria list ────────────────────────────────────────────────────
    if fresher_mode:
        # Fresher: replace experience check with internship + projects check
        experience_criterion = {
            "label": "Internship / Projects Present",
            "pass": has_internship or has_projects
        }
    else:
        experience_criterion = {
            "label": "Relevant Experience (≥2 yrs)",
            "pass": exp_years >= 2
        }

    criteria = [
        {
            "label": "Keyword Match ≥ 50%",
            "pass": keyword_ratio >= 0.5
        },
        experience_criterion,
        {
            "label": "Contact Info Present",
            "pass": bool(re.search(r'\b[\w.-]+@[\w.-]+\.\w+\b', resume_text)
                         or "linkedin" in resume_text.lower()
                         or re.search(r'\+?\d[\d\s\-]{8,}\d', resume_text))
        },
        {
            "label": "Education Section",
            "pass": bool(re.search(
                r'b\.?tech|bachelor|master|m\.?tech|phd|degree|engineering|university|college|b\.?e\b',
                resume_text, re.IGNORECASE
            ))
        },
        {
            "label": "Proper Sections",
            "pass": bool(re.search(
                r'experience|projects?|skills?|education|summary|objective|work history',
                resume_text, re.IGNORECASE
            ))
        },
        {
            "label": "Optimal Length (80–800 words)",
            "pass": 80 <= word_count <= 800
        },
    ]

    pass_count = sum(1 for c in criteria if c["pass"])

    if fresher_mode:
        # Fresher: skills + structural quality matter more than experience years
        # keyword 50% + structure 50% (experience weight redistributed to skills)
        ats_score = min(
            int(keyword_ratio * 50 + (pass_count / len(criteria)) * 50),
            97
        )
    else:
        ats_score = min(
            int(keyword_ratio * 40 + (pass_count / len(criteria)) * 60),
            97
        )

    return {
        "ats_score": ats_score,
        "criteria": criteria,
        "matched_skills": matched,
        "keyword_ratio": keyword_ratio,
        "exp_years": exp_years,
        "has_internship": has_internship,
        "has_projects": has_projects,
    }


def score_candidate(resume_text: str, jd_text: str, fresher_mode: bool = False) -> dict:
    """
    Full candidate scoring pipeline.

    Fresher Mode differences:
    - Experience years NOT used in scoring formula
    - Projects / internships give a real bonus (not just 10%)
    - Skill overlap weighted higher (60%)
    - Lower base penalty — freshers start at fair baseline
    """
    ats_data = calc_ats_score(resume_text, jd_text, fresher_mode=fresher_mode)
    sim = tfidf_cosine_similarity(resume_text, jd_text)

    resume_skills = extract_skills(resume_text)
    matched = ats_data["matched_skills"]
    keyword_ratio = ats_data["keyword_ratio"]
    exp_years = ats_data["exp_years"]

    if fresher_mode:
        # Fresher formula:
        # 60% skill overlap + 40% TF-IDF similarity
        # No experience penalty at all
        # Bonus +8 points if internship found, +5 if projects found
        raw = 0.60 * keyword_ratio + 0.40 * sim
        match_score = int(raw * 100)

        # Bonuses (additive, not multiplicative)
        if ats_data["has_internship"]:
            match_score += 8
        elif ats_data["has_projects"]:
            match_score += 5

        # Freshers get a fair baseline — don't penalize 0 exp
        match_score = max(match_score, int(keyword_ratio * 55))  # skill floor
        match_score = min(match_score, 95)

    else:
        # Experienced formula:
        # 40% skill overlap + 35% TF-IDF + 25% experience years
        exp_score = min(exp_years / 4.0, 1.0)
        raw = 0.40 * keyword_ratio + 0.35 * sim + 0.25 * exp_score
        match_score = min(int(raw * 100 + 10), 99)

    return {
        "match_score": match_score,
        "ats_score": ats_data["ats_score"],
        "criteria": ats_data["criteria"],
        "matched_skills": matched,
        "all_skills": resume_skills,
        "sim": round(sim * 100, 1),
        "skill_score": round(keyword_ratio * 100, 1),
        "exp_years": exp_years,
        "fresher_mode": fresher_mode,
        "has_internship": ats_data["has_internship"],
        "has_projects": ats_data["has_projects"],
    }
