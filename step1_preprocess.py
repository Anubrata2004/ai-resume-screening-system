import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import matplotlib.pyplot as plt
import os

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────

df = pd.read_csv("Resume/Resume.csv")

print("✅ Dataset loaded")
print(f"   Shape      : {df.shape}")
print(f"   Columns    : {list(df.columns)}")
print(f"   Categories : {df['Category'].nunique()} unique")
print()

# ── 2. EXPLORE ────────────────────────────────────────────────────────────────

print("📊 Samples per category:")
cat_counts = df['Category'].value_counts()
print(cat_counts.to_string())
print()

# ── 3. CLEAN TEXT ─────────────────────────────────────────────────────────────

def clean_resume(text):
    """Remove URLs, special chars, extra whitespace."""
    text = str(text)
    text = re.sub(r'http\S+|www\S+', '', text)          # URLs
    text = re.sub(r'[^\w\s]', ' ', text)                 # special chars
    text = re.sub(r'\d+', ' ', text)                     # digits
    text = re.sub(r'\s+', ' ', text).strip()             # extra spaces
    text = text.lower()
    return text

def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    tokens = word_tokenize(text)
    filtered = [w for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(filtered)

print("🔄 Cleaning resume text...")
df['cleaned_resume'] = df['Resume_str'].apply(clean_resume)
df['processed_resume'] = df['cleaned_resume'].apply(remove_stopwords)

# ── 4. ENCODE LABELS ──────────────────────────────────────────────────────────

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['label'] = le.fit_transform(df['Category'])

print(f"✅ Labels encoded — {len(le.classes_)} classes")
print()

# ── 5. QUICK STATS ────────────────────────────────────────────────────────────

df['word_count'] = df['cleaned_resume'].apply(lambda x: len(x.split()))

print("📏 Word count stats (cleaned):")
print(f"   Min    : {df['word_count'].min()}")
print(f"   Max    : {df['word_count'].max()}")
print(f"   Mean   : {df['word_count'].mean():.0f}")
print()

# ── 6. SAVE PROCESSED DATA ───────────────────────────────────────────────────

os.makedirs("data", exist_ok=True)
df.to_csv("data/processed_resumes.csv", index=False)

import pickle
with open("data/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("✅ Saved → data/processed_resumes.csv")
print("✅ Saved → data/label_encoder.pkl")
print()

# ── 7. PLOT CATEGORY DISTRIBUTION ────────────────────────────────────────────

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(12, 6))
cat_counts.plot(kind='bar', color='steelblue', edgecolor='white')
plt.title("Resume Category Distribution", fontsize=14)
plt.xlabel("Category")
plt.ylabel("Count")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("outputs/category_distribution.png", dpi=150)
plt.close()

print("📊 Chart saved → outputs/category_distribution.png")
print()
print("=" * 50)
print("  Step 1 complete! Run step2_ner.py next.")
print("=" * 50)