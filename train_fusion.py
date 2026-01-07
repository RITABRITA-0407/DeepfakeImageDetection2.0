# import pandas as pd
# import numpy as np
# from sklearn.linear_model import LogisticRegression
# import joblib
# from PIL import Image
#
# from preprocessing import preprocess_image
# from model_inference import get_efficientnet_features, get_vit_features
#
# print(">>> Training fusion model")
#
# df = pd.read_csv("deepfake_dataset.csv")
#
# X, y = [], []
#
# for _, row in df.iterrows():
#     try:
#         img = Image.open(row["image_path"]).convert("RGB")
#         img_np = np.array(img)
#
#         processed = preprocess_image(img_np)
#         eff, _ = get_efficientnet_features(processed)
#         vit, _ = get_vit_features(processed)
#
#         X.append(np.concatenate([eff, vit]))
#         y.append(row["label"])
#     except Exception as e:
#         print("Skipping:", e)
#
# X = np.array(X)
# y = np.array(y)
#
# model = LogisticRegression(max_iter=2000)
# model.fit(X, y)
#
# joblib.dump(model, "fusion_model.pkl")
# print(">>> Fusion model saved as fusion_model.pkl")


import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib
from PIL import Image

from preprocessing import preprocess_image
from model_inference import get_efficientnet_features, get_vit_features

print(">>> Training fusion model started")

df = pd.read_csv("deepfake_dataset.csv")

X, y = [], []

for idx, row in df.iterrows():
    try:
        img = Image.open(row["image_path"]).convert("RGB")
        img_np = np.array(img)

        processed = preprocess_image(img_np)

        eff, _ = get_efficientnet_features(processed)
        vit, _ = get_vit_features(processed)

        # 🔒 FORCE FLAT 1D FEATURES
        eff = np.asarray(eff).reshape(-1)
        vit = np.asarray(vit).reshape(-1)

        combined = np.concatenate([eff, vit])

        X.append(combined)
        y.append(int(row["label"]))

        if idx % 10 == 0:
            print(f">>> Processed {idx} samples")

    except Exception as e:
        print(f">>> Skipping {row['image_path']}: {e}")

# Convert to arrays
X = np.asarray(X)
y = np.asarray(y)

print(f">>> Total usable samples: {len(X)}")
print(f">>> Feature vector size: {X.shape[1] if len(X) > 0 else 'N/A'}")

# 🚨 HARD STOP if no data
if len(X) == 0:
    raise RuntimeError("No valid training samples found. Check preprocessing/model outputs.")

# ✅ SAFE SOLVER FOR HIGH-DIM FEATURES
model = LogisticRegression(
    max_iter=3000,
    solver="saga",
    n_jobs=-1,
    verbose=1
)

model.fit(X, y)

joblib.dump(model, "fusion_model.pkl")
print(">>> Fusion model saved as fusion_model.pkl")
