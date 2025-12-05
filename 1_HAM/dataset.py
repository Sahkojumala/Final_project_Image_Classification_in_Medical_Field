# dataset.py

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class HAMDataset(Dataset):
    """
    HAM10000 dataset loader.
    Lukee CSV-tiedoston, etsii kuvat root_dir-kansiosta (myös alikansiot),
    ja palauttaa normalisoidun kuvan + luokan.
    """

    def __init__(self, df, root_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

        # Rakenna nopea lookup-tietorakenne {image_id: koko polku}
        self.id2path = {}
        for dirpath, _, files in os.walk(self.root_dir):
            for f in files:
                if f.lower().endswith(".jpg"):
                    img_id = os.path.splitext(f)[0]  # "abc.jpg" -> "abc"
                    self.id2path[img_id] = os.path.join(dirpath, f)

        if len(self.id2path) == 0:
            raise RuntimeError(
                f"Dataset error: Ei löytynyt yhtään .jpg-tiedostoa hakemistosta {self.root_dir}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Poimitaan image_id, ja varmistetaan ettei .jpg aiheita ongelmia
        image_id = str(self.df.loc[idx, "image_id"])
        image_id = os.path.splitext(image_id)[0]  # poistaa .jpg jos sitä on

        label = int(self.df.loc[idx, "label"])

        if image_id not in self.id2path:
            available_keys_preview = list(self.id2path.keys())[:5]
            raise FileNotFoundError(
                f"Virhe: kuvaa '{image_id}.jpg' ei löytynyt.\n"
                f"root_dir: {self.root_dir}\n"
                f"esimerkkejä löydetyistä kuvatunnuksista: {available_keys_preview}"
            )

        img_path = self.id2path[image_id]
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return {
            "img": image,
            "label": label
        }
