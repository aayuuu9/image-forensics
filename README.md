# AI-Generated Image Forensics and Cyber Threat Detection System

An AI-powered image forensics system that estimates whether an image is real or AI-generated and uses Grad-CAM to show which image regions influenced the prediction.

> AI-generated does not automatically mean malicious. Results are statistical predictions, not proof of authenticity or manipulation.

---

## Current Status

| Component | Status |
|---|---|
| Environment and GenImage data preparation | Done |
| EfficientNet-B0 real-vs-AI detector | Done |
| Robustness and unseen-generator evaluation | Done |
| Grad-CAM heatmaps (notebook) | Done |
| Streamlit upload app | In testing |
| DCGAN and detector comparison | Next |
| U-Net edit localization, EXIF analysis, cyber risk scoring, final app | Planned |

---

## Features

- Detects whether an image is likely **Real** or **AI-generated**
- Shows AI probability, real probability and a confidence interpretation
- Generates Grad-CAM heatmaps for the predicted class
- Accepts JPG, JPEG, PNG and WEBP uploads in the Streamlit app
- Loads the saved checkpoint for inference only, with no retraining

---

## Dataset

A small subset of the **GenImage** benchmark, downloaded from Hugging Face.

| Subset | Content |
|---|---|
| Real images | 2,861 |
| ADM | AI-generated |
| Stable Diffusion v1.5 | AI-generated |
| Wukong | AI-generated |
| **Total** | **5,783** (2,861 real, 2,922 AI-generated) |

Labels: `0 = Real`, `1 = AI-generated`.

The dataset is not included in this repository. Place it under `data/raw/genimage_small/`.

---

## Model

- **Architecture:** EfficientNet-B0 (TIMM), ImageNet-pretrained, one output neuron
- **Loss:** BCEWithLogitsLoss
- **Optimizer:** AdamW
- **Training:** mixed precision (GradScaler), 8 epochs
- **Metrics:** validation accuracy and AUC
- **Best checkpoint:** `checkpoints/detector_effb0.pt`
- **Explainability:** Grad-CAM via `pytorch-grad-cam`, target layer `model.blocks[-1]`

---

## Results

### Robustness to image transformations

| Transformation | Accuracy | AUC |
|---|---:|---:|
| Original | 88.00% | 0.9671 |
| JPEG Q90 | 85.00% | 0.9482 |
| JPEG Q70 | 83.00% | 0.9392 |
| JPEG Q50 | 82.67% | 0.9272 |
| Rescale 0.5x | 77.00% | 0.8861 |
| Center crop 60% | 87.67% | 0.9650 |

### Unseen generator

| Setup | Accuracy | AUC |
|---|---:|---:|
| Train: Stable Diffusion v1.5 + ADM, Test: Wukong | 78.45% | 0.8715 |

---

## Project Structure

```text
image-forensics/
├── checkpoints/          # detector_effb0.pt and other checkpoints
├── configs/
├── data/raw/genimage_small/
│   ├── adm/
│   ├── stable_diffusion_v_1_5/
│   └── wukong/
├── outputs/              # e.g. gradcam_samples.png
├── scripts/
├── src/forensics/        # data, models, utils
├── tests/
├── app.py                # Streamlit upload app
├── detector.ipynb        # training, evaluation, Grad-CAM
├── genforensics_data.py  # dataset scanning, MEAN/STD, ForensicsDataset
└── huggingface.ipynb     # dataset download
```

---

## Setup

Windows, Python 3.11, Conda.

```powershell
conda create -n image-forensics python=3.11
conda activate image-forensics
# install PyTorch with CUDA from https://pytorch.org
pip install torchvision timm streamlit grad-cam pillow numpy
```

Developed on an NVIDIA RTX 4060 Laptop GPU. The app also runs on CPU.

---

## Run the App

Run from the project root, using the Streamlit command (not the VS Code debugger):

```powershell
cd path\to\image-forensics
python -m streamlit run app.py
```

Then upload an image. The app shows the prediction, AI and real probabilities, a confidence level, and the original image beside the Grad-CAM heatmap.

**Important:** the app's preprocessing must match the preprocessing used in training (see `ForensicsDataset` in `genforensics_data.py`), otherwise predictions may be unreliable.

---

## Limitations

- Accuracy drops on generators not seen in training (78.45% on Wukong vs 88.00% on the original test).
- Rescaling and JPEG compression reduce
