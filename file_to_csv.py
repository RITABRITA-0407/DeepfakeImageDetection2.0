import os
import pandas as pd

# ✅ Base dataset folder (ONLY up to test_images)
dataset_dir = r"C:\Users\RITABRITA\Downloads\PythonProject\PythonProject\DeepfakeImageDetection2.0\train_images"

real_dir = os.path.join(dataset_dir, "Real")
fake_dir = os.path.join(dataset_dir, "Fake")

# 🔍 Debug check (VERY IMPORTANT)
print("Real dir exists:", os.path.exists(real_dir))
print("Fake dir exists:", os.path.exists(fake_dir))

data = []

# Real images → label 1
for img in os.listdir(real_dir):
    if img.lower().endswith(('.png', '.jpg', '.jpeg')):
        img_path = os.path.join(real_dir, img)
        data.append([img_path, 1])

# Fake images → label 0
for img in os.listdir(fake_dir):
    if img.lower().endswith(('.png', '.jpg', '.jpeg')):
        img_path = os.path.join(fake_dir, img)
        data.append([img_path, 0])

df = pd.DataFrame(data, columns=["image_path", "label"])
df.to_csv("deepfake_dataset.csv", index=False)

print("✅ CSV created successfully")
print(df.head())
