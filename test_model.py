import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import pickle
import re
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from pdfminer.high_level import extract_text

# ── LOAD MODEL ────────────────────────────────────────────────────────────────

tokenizer = DistilBertTokenizerFast.from_pretrained("resume_model_v5")
model     = DistilBertForSequenceClassification.from_pretrained("resume_model_v5")
model.eval()

with open("resume_model_v5/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

print("✅ Model loaded")

# ── STOPWORDS ─────────────────────────────────────────────────────────────────

STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'can', 'i', 'my', 'me',
    'we', 'our', 'you', 'your', 'he', 'she', 'it', 'they', 'their', 'this',
    'that', 'these', 'those', 'as', 'into', 'through', 'during', 'than',
    'also', 'its', 'about', 'up', 'out', 'per', 'over', 'such', 'between',
    'each', 'both', 'after', 'before', 'so', 'if', 'not', 'no', 'more',
    'other', 'used', 'using', 'use', 'based', 'across', 'within', 'while'
}

SECTION_KEYWORDS = {
    'summary', 'experience', 'skills', 'education', 'projects',
    'certifications', 'languages', 'tools', 'achievements', 'internship',
    'training', 'profile', 'objective', 'work', 'technical', 'professional'
}

# ── DOMAIN SIGNALS ────────────────────────────────────────────────────────────

DOMAIN_SIGNALS = {
    'INFORMATION TECHNOLOGY': [
        'python', 'java', 'javascript', 'software', 'developer', 'engineer',
        'aws', 'docker', 'kubernetes', 'machine learning', 'tensorflow',
        'pytorch', 'nlp', 'api', 'database', 'programming', 'git', 'linux',
        'react', 'angular', 'node', 'flask', 'django', 'cloud', 'devops',
        'backend', 'frontend', 'fullstack', 'microservices', 'agile', 'scrum',
        'mysql', 'postgresql', 'mongodb', 'redis', 'spark', 'hadoop',
        'deep learning', 'neural', 'computer vision', 'data science',
        'information technology', 'software engineering', 'web development'
    ],
    'HR': [
        'recruitment', 'talent', 'payroll', 'onboarding', 'human resources',
        'hiring', 'workforce', 'employee relations', 'performance appraisal',
        'training development', 'hr', 'hris', 'compensation', 'benefits'
    ],
    'ACCOUNTANT': [
        'accounting', 'auditing', 'tax', 'financial reporting', 'balance sheet',
        'tally', 'chartered accountant', 'bookkeeping', 'gst', 'income tax',
        'accounts payable', 'accounts receivable', 'ledger', 'journal'
    ],
    'TEACHER': [
        'teaching', 'classroom', 'curriculum', 'lesson plan', 'students',
        'school', 'cbse', 'education', 'pedagogy', 'academic', 'faculty'
    ],
    'HEALTHCARE': [
        'patient', 'clinical', 'hospital', 'medical', 'nursing', 'doctor',
        'diagnosis', 'treatment', 'healthcare', 'physician', 'pharmacy'
    ],
    'BANKING': [
        'banking', 'loans', 'credit', 'mortgage', 'financial services',
        'investment', 'trading', 'portfolio', 'risk management', 'compliance'
    ],
    'FINANCE': [
        'finance', 'financial analysis', 'budgeting', 'forecasting',
        'investment banking', 'equity', 'derivatives', 'valuation', 'cfa'
    ],
    'ENGINEERING': [
        'mechanical', 'civil', 'electrical', 'structural', 'autocad',
        'solidworks', 'manufacturing', 'construction', 'design engineer',
        'quality control', 'production', 'plant', 'machinery'
    ],
    'SALES': [
        'sales', 'revenue', 'target', 'client', 'customer acquisition',
        'business development', 'crm', 'lead generation', 'b2b', 'b2c',
        'negotiation', 'closing deals', 'pipeline', 'quota'
    ],
    'CHEF': [
        'chef', 'cooking', 'culinary', 'kitchen', 'recipes', 'menu',
        'food preparation', 'restaurant', 'baking', 'catering', 'cuisine'
    ],
    'DESIGNER': [
        'design', 'photoshop', 'illustrator', 'figma', 'sketch', 'ui', 'ux',
        'graphic design', 'visual', 'branding', 'typography', 'adobe'
    ],
    'AVIATION': [
        'aviation', 'pilot', 'aircraft', 'airline', 'flight', 'cockpit',
        'atc', 'airport', 'cabin crew', 'air traffic', 'aeronautical'
    ],
    'ADVOCATE': [
        'advocate', 'lawyer', 'legal', 'law', 'court', 'litigation',
        'legal advice', 'attorney', 'barrister', 'solicitor', 'judiciary'
    ],
    'AGRICULTURE': [
        'agriculture', 'farming', 'crop', 'soil', 'irrigation', 'fertilizer',
        'horticulture', 'agronomy', 'livestock', 'harvesting', 'seeds'
    ],
    'FITNESS': [
        'fitness', 'gym', 'trainer', 'workout', 'nutrition', 'exercise',
        'personal trainer', 'yoga', 'wellness', 'sports', 'coaching'
    ],
    'DIGITAL-MEDIA': [
        'social media', 'content', 'digital marketing', 'seo', 'blogging',
        'video editing', 'youtube', 'instagram', 'photography', 'media'
    ],
    'PUBLIC-RELATIONS': [
        'public relations', 'pr', 'communications', 'press release',
        'media relations', 'brand management', 'publicity', 'events'
    ],
    'CONSULTANT': [
        'consulting', 'consultant', 'advisory', 'strategy', 'management consulting',
        'business analysis', 'stakeholder', 'process improvement', 'mckinsey'
    ],
    'BUSINESS-DEVELOPMENT': [
        'business development', 'partnerships', 'growth', 'market expansion',
        'strategic alliances', 'new markets', 'revenue growth', 'bd'
    ],
}

# ── STEP 1: EXTRACT RAW TEXT ──────────────────────────────────────────────────

def extract_raw_text(pdf_path):
    return extract_text(pdf_path)

# ── STEP 2: CLEAN ALL GARBAGE ─────────────────────────────────────────────────

def clean_raw_text(raw_text):
    text = raw_text
    text = re.sub(r'\(cid:\d+\)', ' ', text)      # remove (cid:127) style
    text = re.sub(r'\bcid\b\s*\d+', ' ', text)    # remove cid 127 style
    text = re.sub(r'http\S+|www\S+', '', text)     # remove URLs
    text = re.sub(r'[^\w\s]', ' ', text)           # remove punctuation
    text = re.sub(r'\s+', ' ', text)               # normalize spaces
    return text.strip().lower()

# ── STEP 3: REBUILD INTO CLEAN FORMAT ────────────────────────────────────────

def rebuild_clean_text(cleaned_text):
    words = cleaned_text.split()

    # Remove duplicate repeated header at top
    if len(words) > 20:
        first10 = words[:10]
        next10  = words[10:20]
        if first10 == next10:
            words = words[10:]

    KEEP_SHORT = {'r', 'c', 'go', 'ai', 'ml', 'bi', 'ui', 'ux', 'qa'}
    filtered = []
    seen     = set()

    for word in words:
        if len(word) <= 2 and word not in KEEP_SHORT:
            continue
        if word in STOPWORDS and word not in SECTION_KEYWORDS:
            continue
        if word.isdigit() and len(word) != 4:
            continue
        if len(filtered) < 30 and word in seen:
            continue
        seen.add(word)
        filtered.append(word)

    return ' '.join(filtered)

# ── STEP 4: DETECT DOMAIN AND PREPEND HEADER ──────────────────────────────────

def detect_and_prepend_header(rebuilt_text):
    text_lower = rebuilt_text.lower()

    scores = {}
    for domain, signals in DOMAIN_SIGNALS.items():
        score = sum(1 for signal in signals if signal in text_lower)
        scores[domain] = score

    best_domain = max(scores, key=scores.get)
    best_score  = scores[best_domain]

    top_scores = {k: v for k, v in sorted(scores.items(), key=lambda x: -x[1]) if v > 0}
    print(f"   Domain scores  : {top_scores}")
    print(f"   Best match     : {best_domain} (score: {best_score})")

    if best_score > 0:
        rebuilt_with_header = f"{best_domain} {rebuilt_text}"
    else:
        rebuilt_with_header = rebuilt_text

    return rebuilt_with_header

# ── PREDICT FUNCTION ──────────────────────────────────────────────────────────

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    )
    with torch.no_grad():
        out = model(**inputs)
    probs = F.softmax(out.logits, dim=-1)[0]
    top3  = torch.topk(probs, 3)
    for i in top3.indices:
        print(f"    {le.classes_[i]:<30} {probs[i]*100:.1f}%")

# ── FULL PIPELINE ─────────────────────────────────────────────────────────────

def process_pdf(pdf_path):
    print(f"\n📄 Processing: {pdf_path}")

    raw_text = extract_raw_text(pdf_path)
    print(f"   Raw extracted  : {len(raw_text)} characters")

    cleaned = clean_raw_text(raw_text)
    print(f"   After cleaning : {len(cleaned)} characters")

    rebuilt = rebuild_clean_text(cleaned)
    rebuilt = detect_and_prepend_header(rebuilt)
    print(f"   After rebuild  : {len(rebuilt)} characters")

    print(f"\n   Rebuilt text (first 300 chars):")
    print(f"   {rebuilt[:300]}")

    print(f"\n   Top 3 predictions:")
    predict(rebuilt)

    return raw_text, rebuilt

# ── RUN TESTS ─────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("TEST 1: test_it_resume.pdf (known good)")
print("="*60)
process_pdf("test_it_resume.pdf")

print("\n" + "="*60)
print("TEST 2: resume_ml_engineer.pdf (previously failing)")
print("="*60)
process_pdf("resume_ml_engineer.pdf")

print("\n✅ All done!")