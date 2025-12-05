#evaluate.py

import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import PADDataset
from models import MyModel
from args import get_args
from sklearn.metrics import balanced_accuracy_score

def main():
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # PAD metadata (muuta tämä polku oikeaksi)
    df = pd.read_csv("../../data/PAD-UFES-20/pad_test.csv")

    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    dataset = PADDataset(df, root_dir="../../data/PAD-UFES-20", transform=tf)
    loader  = DataLoader(dataset, batch_size=32, shuffle=False)

    # Lataa HAM-malli
    model = MyModel(args.backbone, num_classes=2).to(device)

    # model.load_state_dict(torch.load("../1_HAM/checkpoints/best_model_fold_1.pth")["model_state"])

    state = torch.load("../1_HAM/checkpoints/best_model_fold_1.pth")

    model_state = state["model_state"]

    # Poistetaan viimeinen FC-kerros (7-luokkainen)
    model_state = {k: v for k, v in model_state.items() if "fc" not in k}

    missing, unexpected = model.load_state_dict(model_state, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in loader:
            img = batch["img"].to(device)
            labels = batch["label"].to(device)

            out = model(img)
            pred = out.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())

    print("Balanced Acc:", balanced_accuracy_score(y_true, y_pred))

if __name__ == "__main__":
    main()
