import pickle
with open("resume_model_final/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
print(list(le.classes_))