import pandas as pd
import spacy
import re
import pickle
from tqdm import tqdm

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Load processed data
df = pd.read_csv("data/processed_resumes.csv")
print(f"✅ Loaded {len(df)} resumes")
print()

# ── SKILLS KEYWORD LIST ───────────────────────────────────────────────────────

SKILLS = [
    # Programming
    "python", "java", "javascript", "c++", "c#", "r", "sql", "php", "swift",
    "kotlin", "typescript", "ruby", "scala", "go", "rust", "matlab",
    # Web
    "html", "css", "react", "angular", "vue", "node.js", "django", "flask",
    "spring", "jquery", "bootstrap", "rest", "api",
    # Data / ML
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy",
    "tableau", "power bi", "excel", "spss", "hadoop", "spark",
    # Cloud / DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "linux", "jenkins",
    # Databases
    "mysql", "postgresql", "mongodb", "oracle", "sqlite", "redis",
    # Soft skills
    "leadership", "communication", "teamwork", "management", "problem solving",
]

# ── DEGREE KEYWORDS ───────────────────────────────────────────────────────────

DEGREES = [
    "b.tech", "b.e", "b.sc", "b.com", "b.a", "bca", "bba",
    "m.tech", "m.sc", "m.com", "m.a", "mca", "mba",
    "phd", "ph.d", "doctorate",
    "bachelor", "master", "degree", "diploma", "graduate", "postgraduate",
    "b.s", "m.s", "b.e.", "be", "btech", "mtech",
]

# ── EXTRACTION FUNCTIONS ──────────────────────────────────────────────────────

def extract_name(text, doc):
    """Use spaCy PERSON entity for name extraction."""
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            name = ent.text.strip()
            if 2 <= len(name.split()) <= 4:   # realistic name length
                return name
    return "Not found"

def extract_skills(text):
    """Match skills keywords against resume text."""
    text_lower = text.lower()
    found = [skill for skill in SKILLS if skill in text_lower]
    return list(set(found))

def extract_degree(text):
    """Match degree keywords against resume text."""
    text_lower = text.lower()
    found = [deg for deg in DEGREES if deg in text_lower]
    return found[0].upper() if found else "Not found"

def extract_experience(text):
    """Extract years of experience using regex patterns."""
    patterns = [
        r'(\d+)\+?\s*years?\s*of\s*experience',
        r'(\d+)\+?\s*years?\s*experience',
        r'experience\s*of\s*(\d+)\+?\s*years?',
        r'(\d+)\+?\s*yrs?\s*of\s*experience',
        r'(\d+)\+?\s*yrs?\s*experience',
    ]
    text_lower = text.lower()
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            return int(match.group(1))
    return 0   # not explicitly mentioned

# ── RUN EXTRACTION ────────────────────────────────────────────────────────────

print("🔍 Extracting entities from resumes...")
print("   (This may take 1-2 minutes)")
print()

names, skills, degrees, experiences = [], [], [], []

for text in tqdm(df['Resume_str'].fillna(''), desc="Processing"):
    doc = nlp(text[:100000])   # spaCy has token limit; cap at 100k chars
    names.append(extract_name(text, doc))
    skills.append(extract_skills(text))
    degrees.append(extract_degree(text))
    experiences.append(extract_experience(text))

df['name']       = names
df['skills']     = skills
df['degree']     = degrees
df['experience'] = experiences

# ── RESULTS SUMMARY ───────────────────────────────────────────────────────────

print()
print("📊 Extraction Results:")
print(f"   Names found       : {sum(1 for n in names if n != 'Not found')}/{len(df)}")
print(f"   Degrees found     : {sum(1 for d in degrees if d != 'Not found')}/{len(df)}")
print(f"   With experience   : {sum(1 for e in experiences if e > 0)}/{len(df)}")
print(f"   Avg skills/resume : {sum(len(s) for s in skills)/len(df):.1f}")
print()

# ── SAMPLE OUTPUT ─────────────────────────────────────────────────────────────

print("🔎 Sample extractions (first 3 resumes):")
for i in range(3):
    print(f"\n  Resume #{i+1} — Category: {df['Category'].iloc[i]}")
    print(f"    Name       : {df['name'].iloc[i]}")
    print(f"    Degree     : {df['degree'].iloc[i]}")
    print(f"    Experience : {df['experience'].iloc[i]} years")
    print(f"    Skills     : {', '.join(df['skills'].iloc[i][:8]) or 'None found'}")

# ── SAVE ──────────────────────────────────────────────────────────────────────

df.to_csv("data/resumes_with_entities.csv", index=False)
print()
print("✅ Saved → data/resumes_with_entities.csv")
print()
print("=" * 50)
print("  Step 2 complete! Run step3_train.py next.")
print("=" * 50)