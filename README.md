# AI Resume Screening System

An end-to-end AI-powered resume screening system that automatically classifies resumes into 24 job categories using a fine-tuned DistilBERT model. Upload any PDF resume and get instant structured insights including candidate information, skills extraction, and job category prediction.

## Demo

Upload a PDF resume → Get predicted job category with confidence score, extracted skills, candidate info, and downloadable report.

## Features

- **AI Classification** — Fine-tuned DistilBERT model classifies resumes into 24 job categories with confidence scores
- **PDF Support** — Works with any text-based PDF resume regardless of formatting
- **Smart Text Processing** — Automatically cleans PDF extraction artifacts (cid garbage, duplicate headers, noise)
- **Entity Extraction** — Extracts name, email, phone, degree, years of experience using spaCy NLP
- **Skills Detection** — Detects 60+ technical and soft skills from resume text
- **Top 3 Predictions** — Shows top 3 predicted categories with confidence percentages
- **PDF Report** — Download a professionally formatted screening report as PDF
- **JSON Export** — Download structured results as JSON for integration with other systems

## Supported Job Categories

ACCOUNTANT · ADVOCATE · AGRICULTURE · APPAREL · ARTS · AUTOMOBILE · AVIATION · BANKING · BPO · BUSINESS-DEVELOPMENT · CHEF · CONSTRUCTION · CONSULTANT · DESIGNER · DIGITAL-MEDIA · ENGINEERING · FINANCE · FITNESS · HEALTHCARE · HR · INFORMATION-TECHNOLOGY · PUBLIC-RELATIONS · SALES · TEACHER

## Tech Stack

| Component | Technology |
|---|---|
| ML Model | DistilBERT (fine-tuned on 2484 resumes) |
| NLP | spaCy (en_core_web_sm) |
| Web App | Streamlit |
| PDF Extraction | pdfminer.six |
| PDF Generation | ReportLab |
| Deep Learning | PyTorch, HuggingFace Transformers |
| Training | Google Colab (GPU) |

## Project Structure

```
ai-resume-screening-system/
│
├── step1_preprocess.py       # Data loading, cleaning, label encoding
├── step2_ner.py              # Entity extraction (name, skills, degree, experience)
├── step4_evaluate.py         # Model evaluation, confusion matrix, F1 scores
├── step5_app.py              # Streamlit web application (main app)
│
├── test_model.py             # Model testing script with PDF pipeline
├── check_model.py            # Model verification utility
├── check_training.py         # Training data inspection utility
│
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
└── resume_model_v5/          # Fine-tuned model (download separately)
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── label_encoder.pkl
```

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/Anubrata2004/ai-resume-screening-system.git
cd ai-resume-screening-system
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download spaCy model**
```bash
python -m spacy download en_core_web_sm
```

**4. Download the trained model**

The fine-tuned model is not included in this repository due to file size limits.
Train it yourself using the steps below, or download from the releases section.

**5. Run the app**
```bash
streamlit run step5_app.py
```

## Training the Model

If you want to train the model yourself:

**1. Get the dataset**

Download the Resume Dataset from Kaggle:
[https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)

**2. Run preprocessing**
```bash
python step1_preprocess.py
```

**3. Open Google Colab and train**

Upload `processed_resumes.csv` to Google Colab and run the training script with GPU. The training script is included in the notebook used during development.

**4. Download the model**

After training, download the `resume_model_v5/` folder and place it in the project root.

## How It Works

```
PDF Upload
    ↓
Extract raw text (pdfminer)
    ↓
Clean garbage (cid artifacts, URLs, punctuation)
    ↓
Rebuild clean text (remove noise, stopwords)
    ↓
Detect domain → prepend category header
    ↓
DistilBERT tokenization (max 512 tokens)
    ↓
Fine-tuned DistilBERT classification
    ↓
Top 3 predictions with confidence scores
    ↓
spaCy entity extraction (name, email, phone, skills)
    ↓
Display results + Download PDF report / JSON
```

## Model Performance

| Metric | Score |
|---|---|
| Test Accuracy | 87.93% |
| Test F1 Score | 87.72% |
| Training Epochs | 10 |
| Training Samples | 1788 |
| Validation Samples | 199 |
| Test Samples | 497 |
| Total Categories | 24 |

## Requirements

```
streamlit
torch
transformers
spacy
pdfminer.six
reportlab
scikit-learn
pandas
numpy
```

## Known Limitations

- Only works with text-based PDFs (not scanned image PDFs)
- Model performance varies with PDF formatting quality
- Some categories have lower accuracy due to limited training samples (BPO, APPAREL, AUTOMOBILE)

## Author

**Anubrata** — [GitHub](https://github.com/Anubrata2004)

## License

This project is open source and available under the MIT License.
