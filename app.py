import sys
from pathlib import Path

# Make project-root imports work no matter how the app is launched
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from genforensics_data import MEAN, STD

MODEL_PATH = BASE_DIR / "checkpoints" / "detector_effb0.pt"
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="AI Image Forensics", layout="wide")


# ---------------------------------------------------------------
# Model loading (handles the common checkpoint formats)
# ---------------------------------------------------------------
def extract_state_dict(ckpt):
    if isinstance(ckpt, torch.nn.Module):
        return ckpt.state_dict(), "full pickled model object"
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key], f"dict with key '{key}'"
        return ckpt, "raw state_dict"
    raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)

    # weights_only=False: this is your own trusted local file
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    state_dict, fmt = extract_state_dict(ckpt)
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    result = model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, fmt


try:
    model, ckpt_format = load_model()
except Exception as e:
    st.error(f"Could not load the detector: {e}")
    st.stop()


# ---------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------
# IMPORTANT: this must match the eval transform used in training.
# Check ForensicsDataset in genforensics_data.py and pick the same mode.
def build_transform(mode):
    if mode == "Center crop 224 (no resize)":
        geo = [transforms.CenterCrop(IMG_SIZE)]
    elif mode == "Resize 256 + center crop 224":
        geo = [transforms.Resize(256), transforms.CenterCrop(IMG_SIZE)]
    else:  # "Resize to 224x224"
        geo = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    return transforms.Compose(geo), transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


# ---------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------
class LogitTarget:
    """Single-logit model: +1 explains 'AI-generated', -1 explains 'Real'."""

    def __init__(self, sign):
        self.sign = sign

    def __call__(self, model_output):
        return self.sign * model_output


def run_gradcam(x, rgb_float, predicted_ai):
    target_layers = [model.blocks[-1]]
    with GradCAM(model=model, target_layers=target_layers) as cam:
        heat = cam(input_tensor=x, targets=[LogitTarget(1 if predicted_ai else -1)])[0]
    overlay = show_cam_on_image(rgb_float, heat, use_rgb=True)
    return overlay


def interpret(prob_ai):
    conf = max(prob_ai, 1 - prob_ai)
    if conf >= 0.90:
        return "High confidence", "The model is strongly leaning one way on this image."
    if conf >= 0.70:
        return "Moderate confidence", "The model leans one way, but the result is not decisive."
    return "Low confidence", "The model is close to undecided. Treat this result as inconclusive."


# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Preprocessing (must match training)",
        ["Center crop 224 (no resize)", "Resize 256 + center crop 224", "Resize to 224x224"],
    )
    with st.expander("Model info"):
        st.write(f"Device: `{device}`")
        st.write(f"Checkpoint: `{MODEL_PATH.name}`")
        st.write(f"Checkpoint format: {ckpt_format}")
        st.write("Architecture: EfficientNet-B0, 1 output logit")
        st.write("Labels: 0 = Real, 1 = AI-generated")
        st.write("Validation (original test set): 88.0% acc, AUC 0.967")
        st.write("Unseen generator (Wukong): 78.5% acc, AUC 0.872")


# ---------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------
st.title("AI Image Forensics")
st.write("Upload a photograph to estimate whether it is real or AI-generated.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    geo_tf, tensor_tf = build_transform(mode)

    analysed = geo_tf(img)                       # PIL image the model actually sees
    x = tensor_tf(analysed).unsqueeze(0).to(device)

    with torch.no_grad():
        prob_ai = torch.sigmoid(model(x).squeeze()).item()
    prob_real = 1 - prob_ai
    predicted_ai = prob_ai >= 0.5

    st.subheader("Uploaded image")
    st.image(img, caption=f"Original size: {img.width} x {img.height}", width=450)

    st.subheader("Analysis result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", "AI-generated" if predicted_ai else "Likely Real")
    c2.metric("AI probability", f"{prob_ai:.2%}")
    c3.metric("Real probability", f"{prob_real:.2%}")
    st.progress(float(min(max(prob_ai, 0.0), 1.0)))

    level, note = interpret(prob_ai)
    st.write(f"**{level}.** {note}")

    st.subheader("Grad-CAM explanation")
    rgb_float = np.asarray(analysed).astype(np.float32) / 255.0
    overlay = run_gradcam(x, rgb_float, predicted_ai)

    left, right = st.columns(2)
    left.image(analysed, caption="Region analysed by the model", use_container_width=True)
    right.image(
        overlay,
        caption=f"Grad-CAM (evidence for '{'AI-generated' if predicted_ai else 'Real'}')",
        use_container_width=True,
    )

    st.info(
        "Warmer colours mark regions that contributed most to the model's prediction. "
        "This shows where the model looked, not proof of manipulation or generation. "
        "Heatmaps can highlight textures, edges or compression patterns that are "
        "unrelated to how the image was made."
    )
    st.caption(
        "This is a statistical model prediction, not proof of authenticity. "
        "Accuracy drops on images from generators it was not trained on, and on "
        "rescaled or heavily compressed images."
    )



    