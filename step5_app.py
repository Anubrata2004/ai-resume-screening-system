import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import streamlit as st
import pickle
import torch
import re
import json
import spacy
import io
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from pdfminer.high_level import extract_text
import tempfile
import torch.nn.functional as F

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="Resume Screening System", page_icon="📄", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .header-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 100%);
        padding: 2rem 2.5rem; border-radius: 12px; color: white; margin-bottom: 2rem;
    }
    .header-box h1 { color: white; margin: 0; font-size: 2rem; }
    .header-box p  { color: #cce0f5; margin: 0.3rem 0 0; font-size: 1rem; }
    .metric-card {
        background: white; border-radius: 10px; padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); border-left: 4px solid #2d6a9f; margin-bottom: 1rem;
    }
    .metric-card h4 { color: #6c757d; font-size: 0.8rem; margin: 0; text-transform: uppercase; letter-spacing: 1px; }
    .metric-card p  { color: #1e3a5f; font-size: 1.1rem; font-weight: 600; margin: 0.3rem 0 0; }
    .category-badge {
        display: inline-block; background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        color: white; padding: 0.5rem 1.5rem; border-radius: 25px;
        font-size: 1.1rem; font-weight: 700; letter-spacing: 1px;
    }
    .skill-tag {
        display: inline-block; background: #e8f4fd; color: #1e3a5f;
        border: 1px solid #b8d9f0; padding: 0.3rem 0.8rem; border-radius: 20px;
        font-size: 0.85rem; margin: 0.2rem; font-weight: 500;
    }
    .section-title {
        font-size: 1rem; font-weight: 700; color: #1e3a5f; text-transform: uppercase;
        letter-spacing: 1px; border-bottom: 2px solid #2d6a9f; padding-bottom: 0.4rem; margin-bottom: 1rem;
    }
    div[data-testid="stFileUploader"] { border: 2px dashed #2d6a9f; border-radius: 10px; padding: 1rem; background: #f0f7ff; }
    .stProgress > div > div { background-color: #2d6a9f; }
</style>
""", unsafe_allow_html=True)

# ── MODEL DIR ─────────────────────────────────────────────────────────────────

MODEL_DIR = "resume_model_v5"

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
        'business analysis', 'stakeholder', 'process improvement'
    ],
    'BUSINESS-DEVELOPMENT': [
        'business development', 'partnerships', 'growth', 'market expansion',
        'strategic alliances', 'new markets', 'revenue growth', 'bd'
    ],
}

# ── PDF PROCESSING PIPELINE ───────────────────────────────────────────────────

def extract_raw_text(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    raw = extract_text(tmp_path)
    os.unlink(tmp_path)
    return raw

def clean_raw_text(raw_text):
    text = raw_text
    text = re.sub(r'\(cid:\d+\)', ' ', text)      # remove (cid:127) style
    text = re.sub(r'\bcid\b\s*\d+', ' ', text)    # remove cid 127 style
    text = re.sub(r'http\S+|www\S+', '', text)     # remove URLs
    text = re.sub(r'[^\w\s]', ' ', text)           # remove punctuation
    text = re.sub(r'\s+', ' ', text)               # normalize spaces
    return text.strip().lower()

def rebuild_clean_text(cleaned_text):
    words = cleaned_text.split()

    # Remove duplicate repeated header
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

def detect_and_prepend_header(rebuilt_text):
    text_lower = rebuilt_text.lower()
    scores = {}
    for domain, signals in DOMAIN_SIGNALS.items():
        score = sum(1 for signal in signals if signal in text_lower)
        scores[domain] = score
    best_domain = max(scores, key=scores.get)
    best_score  = scores[best_domain]
    if best_score > 0:
        return f"{best_domain} {rebuilt_text}"
    return rebuilt_text

def process_pdf_for_model(uploaded_file):
    """Full pipeline: extract → clean → rebuild → prepend header."""
    raw_text = extract_raw_text(uploaded_file)
    cleaned  = clean_raw_text(raw_text)
    rebuilt  = rebuild_clean_text(cleaned)
    final    = detect_and_prepend_header(rebuilt)
    return raw_text, final

# ── ENTITY EXTRACTION ─────────────────────────────────────────────────────────

SKILLS_LIST = [
    "python","java","javascript","c++","c#","r","sql","php","swift","kotlin",
    "typescript","ruby","scala","go","rust","matlab","html","css","react",
    "angular","vue","node.js","django","flask","spring","jquery","bootstrap",
    "rest","api","machine learning","deep learning","nlp","computer vision",
    "tensorflow","pytorch","keras","scikit-learn","pandas","numpy","tableau",
    "power bi","excel","spss","hadoop","spark","aws","azure","gcp","docker",
    "kubernetes","git","linux","jenkins","mysql","postgresql","mongodb",
    "oracle","sqlite","redis","leadership","communication","teamwork",
    "management","problem solving",
]

DEGREES = [
    "b.tech","b.e","b.sc","b.com","b.a","bca","bba","m.tech","m.sc","m.com",
    "m.a","mca","mba","phd","ph.d","doctorate","bachelor","master","degree",
    "diploma","graduate","postgraduate","b.s","m.s","be","btech","mtech",
]

def extract_name(doc):
    for ent in doc.ents:
        if ent.label_ == "PERSON" and 2 <= len(ent.text.strip().split()) <= 4:
            return ent.text.strip()
    return "Not detected"

def extract_skills(text):
    tl = text.lower()
    return sorted(set(s for s in SKILLS_LIST if s in tl))

def extract_degree(text):
    tl = text.lower()
    found = [d for d in DEGREES if d in tl]
    return found[0].upper() if found else "Not detected"

def extract_experience(text):
    for p in [
        r'(\d+)\+?\s*years?\s*of\s*experience',
        r'(\d+)\+?\s*years?\s*experience',
        r'experience\s*of\s*(\d+)\+?\s*years?',
        r'(\d+)\+?\s*yrs?\s*of\s*experience'
    ]:
        m = re.search(p, text.lower())
        if m:
            return int(m.group(1))
    return None

def extract_email(text):
    m = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    return m.group(0) if m else "Not detected"

def extract_phone(text):
    m = re.search(r'(\+?\d[\d\s\-]{8,14}\d)', text)
    return m.group(0).strip() if m else "Not detected"

# ── PREDICT CATEGORY ──────────────────────────────────────────────────────────

def predict_category(model_text, tokenizer, model, le):
    inputs = tokenizer(
        model_text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    )
    with torch.no_grad():
        outputs = model(**inputs)
    probs    = F.softmax(outputs.logits, dim=-1)[0]
    top3_idx = torch.topk(probs, 3).indices.tolist()
    top3     = [(le.classes_[i], float(probs[i])*100) for i in top3_idx]
    pred     = le.classes_[torch.argmax(probs).item()]
    conf     = float(probs.max()) * 100
    return pred, conf, top3

# ── PDF REPORT GENERATOR ──────────────────────────────────────────────────────

def generate_pdf_report(name, email, phone, degree, experience, skills, pred, conf, top3):
    buffer = io.BytesIO()
    doc    = SimpleDocTemplate(buffer, pagesize=A4,
                               leftMargin=2*cm, rightMargin=2*cm,
                               topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()

    title_style   = ParagraphStyle('T', parent=styles['Title'], fontSize=22,
                                   textColor=colors.HexColor('#1e3a5f'), spaceAfter=4)
    sub_style     = ParagraphStyle('S', parent=styles['Normal'], fontSize=10,
                                   textColor=colors.HexColor('#2d6a9f'), spaceAfter=12)
    heading_style = ParagraphStyle('H', parent=styles['Heading2'], fontSize=13,
                                   textColor=colors.HexColor('#1e3a5f'), spaceBefore=14, spaceAfter=6)
    navy  = colors.HexColor('#1e3a5f')
    blue  = colors.HexColor('#2d6a9f')
    light = colors.HexColor('#e8f4fd')
    gray  = colors.HexColor('#dee2e6')

    def header_ts():
        return TableStyle([
            ('BACKGROUND', (0,0), (-1,0), navy),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0,0), (-1,-1), 10),
            ('ALIGN',      (0,0), (-1,-1), 'CENTER'),
            ('VALIGN',     (0,0), (-1,-1), 'MIDDLE'),
            ('BOX',        (0,0), (-1,-1), 0.5, blue),
            ('INNERGRID',  (0,0), (-1,-1), 0.3, gray),
            ('ROWHEIGHT',  (0,0), (-1,-1), 24),
            ('LEFTPADDING',(0,0), (-1,-1), 10),
        ])

    story = []
    story.append(Paragraph("AI Resume Screening Report", title_style))
    story.append(Paragraph("Generated by Resume Screening System · Powered by DistilBERT & spaCy", sub_style))
    story.append(HRFlowable(width="100%", thickness=2, color=blue, spaceAfter=16))

    story.append(Paragraph("Predicted Job Category", heading_style))
    t = Table([["Category", "Confidence"], [pred, f"{conf:.1f}%"]], colWidths=[10*cm, 5*cm])
    ts = header_ts()
    ts.add('BACKGROUND', (0,1), (-1,1), light)
    ts.add('FONTNAME',   (0,1), (-1,1), 'Helvetica-Bold')
    ts.add('FONTSIZE',   (0,1), (-1,1), 13)
    ts.add('TEXTCOLOR',  (0,1), (-1,1), navy)
    ts.add('ROWHEIGHT',  (0,1), (-1,1), 28)
    t.setStyle(ts)
    story.append(t)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Top 3 Predictions", heading_style))
    top3_data = [["Rank", "Category", "Confidence"]]
    for i, (cat, prob) in enumerate(top3):
        top3_data.append([f"#{i+1}", cat, f"{prob:.1f}%"])
    t2 = Table(top3_data, colWidths=[3*cm, 9*cm, 4*cm])
    ts2 = header_ts()
    ts2.add('ROWBACKGROUND', (0,2), (-1,2), colors.HexColor('#f0f7ff'))
    t2.setStyle(ts2)
    story.append(t2)

    story.append(HRFlowable(width="100%", thickness=1, color=gray, spaceBefore=16, spaceAfter=8))
    story.append(Paragraph("Candidate Information", heading_style))
    info_data = [
        ["Field", "Value"],
        ["Name",       name],
        ["Email",      email],
        ["Phone",      phone],
        ["Degree",     degree],
        ["Experience", f"{experience} years" if experience else "Not mentioned"],
    ]
    t3 = Table(info_data, colWidths=[5*cm, 11*cm])
    ts3 = header_ts()
    ts3.add('ALIGN',         (0,0), (-1,-1), 'LEFT')
    ts3.add('FONTNAME',      (0,1), (0,-1),  'Helvetica-Bold')
    ts3.add('TEXTCOLOR',     (0,1), (0,-1),  blue)
    ts3.add('ROWBACKGROUND', (0,2), (-1,2),  colors.HexColor('#f8f9fa'))
    ts3.add('ROWBACKGROUND', (0,4), (-1,4),  colors.HexColor('#f8f9fa'))
    t3.setStyle(ts3)
    story.append(t3)

    story.append(HRFlowable(width="100%", thickness=1, color=gray, spaceBefore=16, spaceAfter=8))
    story.append(Paragraph("Detected Skills", heading_style))
    skills_text = "   ·   ".join(skills) if skills else "No skills detected."
    story.append(Paragraph(skills_text, ParagraphStyle('sk', parent=styles['Normal'],
                                                        fontSize=10, leading=18,
                                                        textColor=navy)))
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1, color=gray))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Resume Screening System · Built with DistilBERT, spaCy & Streamlit",
                            ParagraphStyle('ft', parent=styles['Normal'], fontSize=8,
                                           textColor=colors.HexColor('#adb5bd'), alignment=1)))
    doc.build(story)
    buffer.seek(0)
    return buffer

# ── LOAD MODEL ────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    tok   = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    mdl   = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    mdl.eval()
    with open(f"{MODEL_DIR}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    nlp = spacy.load("en_core_web_sm")
    return tok, mdl, le, nlp

# ── HEADER ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="header-box">
    <h1>📄 AI Resume Screening System</h1>
    <p>Powered by DistilBERT · spaCy NLP · Upload a resume PDF to get instant structured insights</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading AI model..."):
    try:
        tokenizer, model, le, nlp = load_model()
        st.success(f"✅ Model loaded — {len(le.classes_)} job categories")
    except Exception as e:
        st.error(f"❌ Could not load model: {e}")
        st.stop()

# ── UPLOAD ────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-title">Upload Resume</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Drop your PDF resume here or click to browse",
    type=["pdf"], help="Only PDF format is supported"
)

# ── PROCESS ───────────────────────────────────────────────────────────────────

if uploaded_file:
    with st.spinner("🔍 Analysing resume..."):

        # Full pipeline — extract, clean, rebuild, predict
        raw_text, model_text = process_pdf_for_model(uploaded_file)

        if not raw_text.strip():
            st.error("Could not extract text. Try a text-based PDF (not scanned image).")
            st.stop()

        # Entity extraction uses raw text (for name, email, phone, skills)
        doc        = nlp(raw_text[:100000])
        name       = extract_name(doc)
        email      = extract_email(raw_text)
        phone      = extract_phone(raw_text)
        skills     = extract_skills(raw_text)
        degree     = extract_degree(raw_text)
        experience = extract_experience(raw_text)

        # Prediction uses cleaned rebuilt text
        pred, conf, top3 = predict_category(model_text, tokenizer, model, le)

    st.markdown("---")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown('<div class="section-title">Predicted Job Category</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="category-badge">🏆 {pred}</div>', unsafe_allow_html=True)
        st.markdown(f"<br>**Confidence: {conf:.1f}%**", unsafe_allow_html=True)
        st.progress(conf / 100)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Top 3 Predictions</div>', unsafe_allow_html=True)
        medals = ["🥇", "🥈", "🥉"]
        for i, (cat, prob) in enumerate(top3):
            ca, cb = st.columns([3, 1])
            with ca:
                st.markdown(f"{medals[i]} **{cat}**")
                st.progress(prob / 100)
            with cb:
                st.markdown(f"<br>{prob:.1f}%", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-title">Candidate Info</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-card"><h4>👤 Name</h4><p>{name}</p></div>
        <div class="metric-card"><h4>📧 Email</h4><p>{email}</p></div>
        <div class="metric-card"><h4>📞 Phone</h4><p>{phone}</p></div>
        <div class="metric-card"><h4>🎓 Degree</h4><p>{degree}</p></div>
        <div class="metric-card"><h4>💼 Experience</h4>
            <p>{f"{experience} years" if experience else "Not mentioned"}</p></div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-title">Detected Skills</div>', unsafe_allow_html=True)
    if skills:
        st.markdown(
            " ".join([f'<span class="skill-tag">✓ {s}</span>' for s in skills]),
            unsafe_allow_html=True
        )
    else:
        st.info("No skills detected from the predefined list.")

    st.markdown("---")
    with st.expander("📄 View extracted resume text"):
        st.text_area(
            "Raw text",
            raw_text[:3000] + ("..." if len(raw_text) > 3000 else ""),
            height=300, disabled=True
        )

    st.markdown("---")
    st.markdown('<div class="section-title">Export Results</div>', unsafe_allow_html=True)
    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
        pdf_buffer = generate_pdf_report(
            name, email, phone, degree, experience,
            skills, pred, conf, top3
        )
        st.download_button(
            label="⬇️ Download Report as PDF",
            data=pdf_buffer,
            file_name=f"resume_report_{pred.lower().replace(' ','_')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    with dl_col2:
        result_json = {
            "candidate": {
                "name": name, "email": email, "phone": phone,
                "degree": degree,
                "experience": f"{experience} years" if experience else "Not mentioned",
                "skills": skills
            },
            "prediction": {
                "category": pred,
                "confidence": f"{conf:.1f}%",
                "top3": [{"category": c, "confidence": f"{p:.1f}%"} for c, p in top3]
            }
        }
        st.download_button(
            label="⬇️ Download Results as JSON",
            data=json.dumps(result_json, indent=2),
            file_name=f"resume_analysis_{pred.lower().replace(' ','_')}.json",
            mime="application/json",
            use_container_width=True
        )

else:
    st.markdown("""
    <div style="text-align:center; padding: 3rem; color: #6c757d;">
        <h2>📂 Upload a PDF resume to get started</h2>
        <p>The system will extract candidate info, detect skills, and classify into one of
        <b>24 job categories</b> using fine-tuned DistilBERT.</p>
        <br>
        <p>✅ Name, Email, Phone &nbsp;|&nbsp; ✅ Skills extraction &nbsp;|&nbsp;
        ✅ Degree &amp; Experience &nbsp;|&nbsp; ✅ AI Category prediction &nbsp;|&nbsp;
        ✅ PDF Report download</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#6c757d; font-size:0.85rem; padding: 0.5rem;">
    Built with DistilBERT · spaCy · Streamlit &nbsp;|&nbsp; Resume Screening System · NLP Project
</div>
""", unsafe_allow_html=True)