# # import pandas as pd
# # from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# # import matplotlib.pyplot as plt
# # from preprocessing import preprocess_image
# # from model_inference import get_efficientnet_features, get_vit_features
# # from fusion import fuse_and_classify
# # import numpy as np
# # from PIL import Image
# # import os
# # os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# # os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# # os.environ["OMP_NUM_THREADS"] = "2"
# # os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
# # os.environ["TF_NUM_INTEROP_THREADS"] = "2"
# # print(">>> evaluate.py started")
# #
# # # Load test data
# # test_df = pd.read_csv('deepfake_dataset.csv')
# # print(">>> Dataset loaded")
# #
# # y_true = []
# # y_pred = []
# #
# # for _, row in test_df.iterrows():
# #     try:
# #         # Load image from path
# #         image = Image.open(row['image_path']).convert("RGB")
# #         image_np = np.array(image)
# #         processed_img = preprocess_image(image_np)
# #
# #         eff_features, _ = get_efficientnet_features(processed_img)
# #         vit_features, _ = get_vit_features(processed_img)
# #         prediction, _, _ = fuse_and_classify(eff_features, vit_features)
# #
# #         y_true.append(row['label'])
# #         y_pred.append(prediction)
# #     except:
# #         continue
# #
# # # Compute and display
# # cm = confusion_matrix(y_true, y_pred)
# # disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fake', 'Real'])
# # disp.plot()
# # plt.show()
# # print("Confusion Matrix:\n", cm)
#
#
# import os
# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
# os.environ["TF_NUM_INTEROP_THREADS"] = "1"
#
# import cv2
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from PIL import Image
# from tqdm import tqdm
# from mtcnn import MTCNN
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
#
# from model_inference import get_efficientnet_features, get_vit_features
# from fusion import fuse_and_classify
#
# print(">>> evaluate.py started")
#
# # ---------------------------
# # INIT
# # ---------------------------
# detector = MTCNN()
# IMG_SIZE = 224
# CONF_THRESHOLD = 0.90
#
# # ---------------------------
# # FACE UTILS
# # ---------------------------
# def center_crop(img):
#     h, w, _ = img.shape
#     s = min(h, w)
#     y = (h - s) // 2
#     x = (w - s) // 2
#     return img[y:y+s, x:x+s]
#
#
# def preprocess_image_mtcnn(image_np):
#     detections = detector.detect_faces(image_np)
#
#     if not detections:
#         face = center_crop(image_np)
#     else:
#         best = max(detections, key=lambda d: d["box"][2] * d["box"][3])
#         if best["confidence"] < CONF_THRESHOLD:
#             face = center_crop(image_np)
#         else:
#             x, y, w, h = best["box"]
#             x, y = max(0, x), max(0, y)
#             face = image_np[y:y+h, x:x+w]
#
#     face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
#     face = face / 255.0
#     return Image.fromarray((face * 255).astype(np.uint8))
#
#
# # ---------------------------
# # LOAD DATA
# # ---------------------------
# df = pd.read_csv("deepfake_dataset.csv")
# print(f">>> Loaded {len(df)} samples")
#
# y_true, y_pred = [], []
#
# # ---------------------------
# # MAIN LOOP
# # ---------------------------
# for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
#     try:
#         image = Image.open(row["image_path"]).convert("RGB")
#         image_np = np.array(image)
#
#         processed_img = preprocess_image_mtcnn(image_np)
#
#         eff_features, _ = get_efficientnet_features(processed_img)
#         vit_features, _ = get_vit_features(processed_img)
#
#         prediction, _, _ = fuse_and_classify(eff_features, vit_features)
#
#         y_true.append(row["label"])
#         y_pred.append(prediction)
#
#     except Exception as e:
#         print(f"[SKIPPED] {row['image_path']} | {e}")
#         continue
#
# # ---------------------------
# # METRICS
# # ---------------------------
# print(">>> Evaluation complete")
#
# cm = confusion_matrix(y_true, y_pred)
# disp = ConfusionMatrixDisplay(
#     confusion_matrix=cm,
#     display_labels=["Fake", "Real"]
# )
#
# disp.plot(cmap="Blues")
# plt.title("Confusion Matrix")
# plt.show()
#
# print("Confusion Matrix:\n", cm)



# import os
# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
# os.environ["TF_NUM_INTEROP_THREADS"] = "1"
#
# import sys
# print(">>> evaluate.py started", flush=True)
#
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from PIL import Image
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# from tqdm import tqdm
#
# print(">>> Imports done", flush=True)
#
# from preprocessing import preprocess_image
# print(">>> preprocessing imported", flush=True)
#
# from model_inference import get_efficientnet_features, get_vit_features
# print(">>> model_inference imported", flush=True)
#
# from fusion import fuse_and_classify
# print(">>> fusion imported", flush=True)
#
#
# def main():
#     print(">>> main() entered", flush=True)
#
#     test_df = pd.read_csv("deepfake_dataset.csv")
#     print(f">>> Dataset loaded: {len(test_df)} images", flush=True)
#
#     y_true, y_pred = [], []
#
#     for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Evaluating"):
#         try:
#             image = Image.open(row["image_path"]).convert("RGB")
#             image_np = np.array(image)
#
#             processed_img = preprocess_image(image_np)
#
#             eff_features, _ = get_efficientnet_features(processed_img)
#             vit_features, _ = get_vit_features(processed_img)
#
#             prediction, _, _ = fuse_and_classify(eff_features, vit_features)
#
#             y_true.append(row["label"])
#             y_pred.append(prediction)
#
#         except Exception as e:
#             print(f"[SKIP] {row['image_path']} | {e}", flush=True)
#
#     print(">>> Evaluation loop finished", flush=True)
#
#     cm = confusion_matrix(y_true, y_pred)
#     disp = ConfusionMatrixDisplay(cm, display_labels=["Fake", "Real"])
#     disp.plot()
#     plt.show()
#
#     print("Confusion Matrix:\n", cm, flush=True)
#
#
# if __name__ == "__main__":
#     main()


import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

print(">>> evaluate.py started", flush=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from preprocessing import preprocess_image
from model_inference import get_efficientnet_features, get_vit_features
from fusion import fuse_and_classify


# ================= CONFIG =================
DATASET_CSV = "deepfake_dataset.csv"
MAX_SAMPLES = 10000        # 🔥 CHANGE TO 2000 IF YOU WANT
SAVE_RESULTS = True
RESULTS_CSV = "evaluation_results.csv"
# =========================================


def main():
    print(">>> main() entered", flush=True)

    df = pd.read_csv(DATASET_CSV)
    print(f">>> Dataset loaded: {len(df)} images", flush=True)

    df = df.sample(frac=1).reset_index(drop=True)  # shuffle

    y_true, y_pred, y_conf = [], [], []
    used = 0

    for row in tqdm(df.itertuples(index=False), total=MAX_SAMPLES, desc="Evaluating"):
        if used >= MAX_SAMPLES:
            break

        try:
            img = Image.open(row.image_path).convert("RGB")
            img_np = np.array(img)

            processed = preprocess_image(img_np)

            eff, _ = get_efficientnet_features(processed)
            vit, _ = get_vit_features(processed)

            pred, conf, _ = fuse_and_classify(eff, vit)

            y_true.append(int(row.label))
            y_pred.append(int(pred))
            y_conf.append(float(conf))

            used += 1

        except Exception as e:
            print(f"[SKIP] {row.image_path} | {e}", flush=True)

    print(f"\n>>> Total usable samples: {used}", flush=True)

    # ================= METRICS =================
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("\n===== EVALUATION METRICS =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Real", "Fake"]))

    # ================= CONFUSION MATRIX =================
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "Fake"]
    )

    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    print("Confusion Matrix:\n", cm, flush=True)

    # ================= SAVE RESULTS =================
    if SAVE_RESULTS:
        out = pd.DataFrame({
            "true_label": y_true,
            "predicted_label": y_pred,
            "confidence": y_conf
        })
        out.to_csv(RESULTS_CSV, index=False)
        print(f">>> Results saved to {RESULTS_CSV}", flush=True)


if __name__ == "__main__":
    main()
