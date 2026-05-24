# save as check_training.py
import pandas as pd

df = pd.read_csv("data/processed_resumes.csv")
it_resumes = df[df['Category'] == 'INFORMATION-TECHNOLOGY']['Resume_str']
print(f"IT resumes count: {len(it_resumes)}")

for i in range(3):
    print(f"\n{'='*60}")
    print(f"IT Resume #{i+1} (first 300 chars):")
    print(it_resumes.iloc[i][:300])