# dataset.py

# lataa kuvat PAD-datasetista

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class PADDataset(Dataset):
    def __init__(self, df, root_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

        self.id2path = {}
        for dirpath, _, files in os.walk(self.root_dir):
            for f in files:
                if f.lower().endswith(".png"):
                    img_id = os.path.splitext(f)[0]
                    self.id2path[img_id] = os.path.join(dirpath, f)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image_id = str(self.df.loc[idx, "image_id"])
        image_id = os.path.splitext(image_id)[0]
        label = int(self.df.loc[idx, "label"])

        img_path = self.id2path[image_id]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return {"img": img, "label": label}

