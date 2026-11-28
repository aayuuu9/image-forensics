from pathlib import Path

import pandas as pd
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def scan_small(root, seed=42):
    """Layout: <generator>/ai/... and <generator>/nature/...
    nature = real (0), ai = fake (1). Unreadable images are skipped."""
    rows, bad = [], 0
    root = Path(root)
    for f in root.rglob("*"):
        if ".cache" in f.parts or f.suffix.lower() not in IMG_EXTS:
            continue
        try:
            with Image.open(f) as im:
                im.verify()
        except Exception:
            bad += 1
            continue
        parts = f.relative_to(root).parts
        if "nature" in parts:
            rows.append((str(f), 0, "nature"))
        else:
            rows.append((str(f), 1, parts[0]))
    print(f"Skipped {bad} unreadable images")
    df = pd.DataFrame(rows, columns=["path", "label", "generator"])
    if df.empty:
        raise FileNotFoundError(f"No images found under {root}")
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_transform(train: bool, size: int = 224):
    # No Resize on purpose: resizing erases generator fingerprints.
    if train:
        return T.Compose([T.RandomCrop(size, pad_if_needed=True),
                          T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


class ForensicsDataset(Dataset):
    def __init__(self, df, train=False, size=224):
        self.df = df.reset_index(drop=True)
        self.tf = make_transform(train, size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("RGB")
        return self.tf(img), float(r["label"])