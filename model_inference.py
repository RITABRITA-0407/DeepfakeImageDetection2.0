import timm
import torch
from PIL import Image
import numpy as np

# Load pretrained models locally (CPU)
device = torch.device('cpu')
eff_model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=1000).to(device).eval()
vit_model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=1000).to(device).eval()

# Preprocessing transforms (timm handles this)
eff_transform = timm.data.create_transform(**timm.data.resolve_data_config(eff_model.pretrained_cfg), is_training=False)
vit_transform = timm.data.create_transform(**timm.data.resolve_data_config(vit_model.pretrained_cfg), is_training=False)

def get_efficientnet_features(image: Image.Image):
    # Transform and infer
    input_tensor = eff_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = eff_model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze().numpy()
    confidence = np.max(probs)
    return probs, confidence

def get_vit_features(image: Image.Image):
    # Transform and infer
    input_tensor = vit_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = vit_model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze().numpy()
    confidence = np.max(probs)
    return probs, confidence