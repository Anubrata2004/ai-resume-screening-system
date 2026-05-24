# save as check_model.py and run it
import os

files = {
    "resume_model_final":    "resume_model_final/model.safetensors",
    "resume_model_final_v2": "resume_model_final_v2/model.safetensors",
    "resume_model_final_v3": "resume_model_final_v3/model.safetensors",
}

for name, path in files.items():
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"{name}: {size_mb:.1f} MB")
    else:
        print(f"{name}: NOT FOUND")