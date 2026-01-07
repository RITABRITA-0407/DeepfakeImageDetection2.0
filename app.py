from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
import io
import numpy as np
import matplotlib.pyplot as plt
from preprocessing import preprocess_image
from model_inference import get_efficientnet_features, get_vit_features
from fusion import fuse_and_classify

app = FastAPI(title="Deepfake Detector API")


@app.get("/")
def root():
    return {"message": "Deepfake Detection API is running", "status": "OK"}


@app.post("/predict")
async def predict_deepfake(file: UploadFile = File(...)):
    try:
        # Read and convert to PIL
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Convert to NumPy array
        image_np = np.array(image)

        # Preprocess
        processed_img = preprocess_image(image_np)

        # Get features
        eff_features, eff_conf = get_efficientnet_features(processed_img)
        vit_features, vit_conf = get_vit_features(processed_img)

        # Fuse and classify
        prediction, overall_conf, probs = fuse_and_classify(eff_features, vit_features)

        # Enhanced confidence
        enhanced_conf = 0.5 * eff_conf + 0.5 * vit_conf

        # Visualization
        # viz = (
        #     f"EfficientNet Conf: {eff_conf:.2f}\n"
        #     f"ViT Conf: {vit_conf:.2f}\n"
        #     f"Overall Conf: {overall_conf:.2f}\n"
        #     f"Enhanced Conf: {enhanced_conf:.2f}\n\n"
        #     f"Fake: {'#' * int(probs[0] * 20)} ({probs[0]:.2f})\n"
        #     f"Real: {'#' * int(probs[1] * 20)} ({probs[1]:.2f})"
        # )

        return {
            "prediction": "Real" if prediction == 1 else "Fake",
            "confidences": {
                "efficientnet": float(eff_conf),
                "vit": float(vit_conf),
                "overall": float(overall_conf),
                "enhanced": float(enhanced_conf)
            },
            "probabilities": {"fake": float(probs[0]), "real": float(probs[1])},
            # "visualization": viz
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# @app.post("/predict_viz")
# async def predict_with_viz(file: UploadFile = File(...)):
#     try:
#         image_bytes = await file.read()
#         image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#         image_np = np.array(image)
#         processed_img = preprocess_image(image_np)
#
#         eff_features, _ = get_efficientnet_features(processed_img)
#         vit_features, _ = get_vit_features(processed_img)
#         prediction, overall_conf, probs = fuse_and_classify(eff_features, vit_features)
#
#         fig, ax = plt.subplots()
#         ax.bar(["Fake", "Real"], probs)
#         ax.set_ylim(0, 1)
#         ax.set_title(f"Prediction: {'Real' if prediction else 'Fake'} (Conf: {overall_conf:.2f})")
#
#         buf = io.BytesIO()
#         plt.savefig(buf, format="png")
#         plt.close(fig)
#         buf.seek(0)
#
#         return StreamingResponse(buf, media_type="image/png")
#
#     except Exception as e:
#         return JSONResponse(status_code=500, content={"error": str(e)})