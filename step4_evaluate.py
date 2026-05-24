import pandas as pd
import numpy as np
import pickle
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    f1_score, accuracy_score, classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)
from torch.utils.data import DataLoader, Dataset as TorchDataset

# ── LOAD MODEL & TOKENIZER ────────────────────────────────────────────────────

MODEL_DIR = "resume_model_final"

print("🔄 Loading model and tokenizer...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)

with open(f"{MODEL_DIR}/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
print(f"✅ Model loaded on {device}")
print(f"   Classes : {len(le.classes_)}")
print()

# ── LOAD TEST DATA ────────────────────────────────────────────────────────────

df = pd.read_csv("data/processed_resumes.csv")
df["cleaned_resume"] = df["cleaned_resume"].fillna("")
df["label"] = le.transform(df["Category"])

_, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
print(f"📊 Test samples : {len(test_df)}")
print()

# ── PYTORCH DATASET ───────────────────────────────────────────────────────────

class ResumeDataset(TorchDataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding="max_length",
            max_length=max_len
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      torch.tensor(self.encodings["input_ids"][idx]),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx]),
            "label":          torch.tensor(self.labels[idx])
        }

print("🔄 Tokenizing test set...")
test_dataset = ResumeDataset(
    test_df["cleaned_resume"].values,
    test_df["label"].values,
    tokenizer
)
test_loader = DataLoader(test_dataset, batch_size=32)

# ── RUN PREDICTIONS ───────────────────────────────────────────────────────────

print("🔍 Running predictions...")
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in test_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds   = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

# ── METRICS ───────────────────────────────────────────────────────────────────

accuracy = accuracy_score(all_labels, all_preds)
f1       = f1_score(all_labels, all_preds, average="weighted")

print()
print("=" * 50)
print(f"  Accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  F1 Score : {f1:.4f}  ({f1*100:.2f}%)")
print("=" * 50)
print()

# Per-category F1
print("📊 Per-category F1 scores:")
report = classification_report(
    all_labels, all_preds,
    target_names=le.classes_,
    output_dict=True
)
per_class = {cls: report[cls]["f1-score"] for cls in le.classes_}
for cls, score in sorted(per_class.items(), key=lambda x: -x[1]):
    bar = "█" * int(score * 20)
    print(f"   {cls:<25} {score:.3f}  {bar}")

# ── CONFUSION MATRIX ──────────────────────────────────────────────────────────

print()
print("📊 Saving confusion matrix...")

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(16, 14))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_,
    linewidths=0.5
)
plt.title("Confusion Matrix — Resume Category Classification", fontsize=14, pad=15)
plt.xlabel("Predicted", fontsize=12)
plt.ylabel("Actual", fontsize=12)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.close()

# ── F1 BAR CHART ─────────────────────────────────────────────────────────────

categories = list(per_class.keys())
f1_scores  = [per_class[c] for c in categories]
colors     = ["#2196F3" if s >= 0.85 else "#FF9800" if s >= 0.70 else "#F44336" for s in f1_scores]

plt.figure(figsize=(14, 7))
bars = plt.barh(categories, f1_scores, color=colors, edgecolor="white")
plt.axvline(x=0.85, color="green",  linestyle="--", alpha=0.7, label="Good (0.85)")
plt.axvline(x=0.70, color="orange", linestyle="--", alpha=0.7, label="Fair (0.70)")
plt.xlabel("F1 Score")
plt.title("F1 Score per Resume Category", fontsize=13)
plt.xlim(0, 1.05)
plt.legend()
for bar, score in zip(bars, f1_scores):
    plt.text(score + 0.01, bar.get_y() + bar.get_height()/2,
             f"{score:.2f}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig("outputs/f1_per_category.png", dpi=150)
plt.close()

print("✅ Saved → outputs/confusion_matrix.png")
print("✅ Saved → outputs/f1_per_category.png")
print()
print("=" * 50)
print("  Step 4 complete! Run step5_app.py next.")
print("=" * 50)