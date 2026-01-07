# # # from sklearn.linear_model import LogisticRegression
# # # import numpy as np
# # #
# # # # Simple fusion classifier (train on dummy data if needed; here it's basic)
# # # fusion_model = LogisticRegression(max_iter=1000)
# # # # For demo, fit on random data (replace with real training)
# # # dummy_X = np.random.rand(100, 2000)  # 100 samples, 2000 features
# # # dummy_y = np.random.randint(0, 2, 100)  # Binary labels
# # # fusion_model.fit(dummy_X, dummy_y)
# # #
# # #
# # # def fuse_and_classify(eff_features, vit_features):
# # #     # Concatenate features
# # #     combined = np.concatenate([eff_features, vit_features])
# # #
# # #     # Predict
# # #     prediction = fusion_model.predict([combined])[0]
# # #     probs = fusion_model.predict_proba([combined])[0]  # [prob_fake, prob_real]
# # #     overall_confidence = probs[prediction]
# # #
# # #     return prediction, overall_confidence, probs
# #
# #
# # from sklearn.linear_model import LogisticRegression
# # import numpy as np
# # import pandas as pd
# # from preprocessing import preprocess_image
# # from model_inference import get_efficientnet_features, get_vit_features
# # from PIL import Image
# #
# # # Load training data
# # train_df = pd.read_csv('deepfake_dataset.csv')  # Ensure this file exists
# #
# # # Extract features and labels
# # X_train = []
# # y_train = []
# #
# # for _, row in train_df.iterrows():
# #     try:
# #         image = Image.open(row['image_path']).convert("RGB")
# #         image_np = np.array(image)
# #         processed_img = preprocess_image(image_np)
# #
# #         eff_features, _ = get_efficientnet_features(processed_img)
# #         vit_features, _ = get_vit_features(processed_img)
# #
# #         combined = np.concatenate([eff_features, vit_features])
# #         X_train.append(combined)
# #         y_train.append(row['label'])
# #     except Exception as e:
# #         print(f"Skipping {row['image_path']}: {e}")
# #         continue
# #
# # X_train = np.array(X_train)
# # y_train = np.array(y_train)
# #
# # # Train the model
# # fusion_model = LogisticRegression(max_iter=1000)
# # if len(X_train) > 0:
# #     fusion_model.fit(X_train, y_train)
# #     print(f"Model trained on {len(X_train)} samples.")
# # else:
# #     print("No training data found. Using dummy model.")
# #     # Fallback to dummy if no data
# #     dummy_X = np.random.rand(100, 2000)
# #     dummy_y = np.random.randint(0, 2, 100)
# #     fusion_model.fit(dummy_X, dummy_y)
# #
# #
# # def fuse_and_classify(eff_features, vit_features):
# #     combined = np.concatenate([eff_features, vit_features])
# #     prediction = fusion_model.predict([combined])[0]
# #     probs = fusion_model.predict_proba([combined])[0]
# #     overall_confidence = probs[prediction]
# #     return prediction, overall_confidence, probs
#
#
# import numpy as np
# import joblib
# import threading
#
# _fusion_model = None
# _lock = threading.Lock()
#
# MODEL_PATH = "fusion_model.pkl"
#
#
# def get_fusion_model():
#     global _fusion_model
#     if _fusion_model is None:
#         with _lock:
#             if _fusion_model is None:
#                 print(">>> Loading fusion model...", flush=True)
#                 _fusion_model = joblib.load(MODEL_PATH)
#                 print(">>> Fusion model loaded", flush=True)
#     return _fusion_model
#
#
# def fuse_and_classify(eff_features, vit_features):
#     model = get_fusion_model()
#
#     combined = np.concatenate([eff_features, vit_features]).reshape(1, -1)
#
#     prediction = model.predict(combined)[0]
#     probs = model.predict_proba(combined)[0]
#     confidence = probs[prediction]
#
#     return int(prediction), float(confidence), probs


import numpy as np
import joblib
import threading

_fusion_model = None
_lock = threading.Lock()

MODEL_PATH = "fusion_model.pkl"


def get_fusion_model():
    global _fusion_model
    if _fusion_model is None:
        with _lock:
            if _fusion_model is None:
                print(">>> Loading fusion model...", flush=True)
                _fusion_model = joblib.load(MODEL_PATH)
                print(">>> Fusion model loaded", flush=True)
    return _fusion_model


def fuse_and_classify(eff_features, vit_features):
    """
    eff_features: array-like (N,) or (1, N)
    vit_features: array-like (M,) or (1, M)
    """

    model = get_fusion_model()

    # --- SAFETY: flatten everything ---
    eff = np.asarray(eff_features, dtype=np.float32).reshape(-1)
    vit = np.asarray(vit_features, dtype=np.float32).reshape(-1)

    combined = np.concatenate([eff, vit]).reshape(1, -1)

    # --- SAFETY: feature size check ---
    expected = model.coef_.shape[1]
    if combined.shape[1] != expected:
        raise ValueError(
            f"Fusion feature size mismatch: got {combined.shape[1]}, expected {expected}"
        )

    probs = model.predict_proba(combined)[0]
    prediction = int(np.argmax(probs))
    confidence = float(probs[prediction])

    return prediction, confidence, probs
