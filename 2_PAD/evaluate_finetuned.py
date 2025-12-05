# evaluate_finetuned.py

# arvioi perusmallin (ham_to_pad_finetuned.pth)

import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report

from dataset import PADDataset
from models import MyModel
from args import get_args

def main():
    args = get_args()

    print("\n=== Evaluoidaan fine-tunattu malli PAD-testidatalla ===\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------------------------------------
    # 1. Lue testidata
    df = pd.read_csv("../../data/PAD-UFES-20/pad_test.csv")
    print("Testikuvia:", len(df))

    # -----------------------------------------------------------
    # 2. Transformit
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    dataset = PADDataset(
        df,
        root_dir="../../data/PAD-UFES-20",
        transform=tf
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # -----------------------------------------------------------
    # 3. Lataa 2-luokkainen malli
    model = MyModel(args.backbone, num_classes=2).to(device)

    # -----------------------------------------------------------
    # 4. Lataa fine-tunattu checkpoint
    print("\nLadataan fine-tunattu malli...")
    state = torch.load("checkpoints/ham_to_pad_finetuned.pth", map_location=device)
    model.load_state_dict(state)

    model.eval()

    # -----------------------------------------------------------
    # 5. Evaluointi
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in loader:
            img = batch["img"].to(device)
            labels = batch["label"].to(device)

            out = model(img)
            preds = out.argmax(dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # -----------------------------------------------------------
    # 6. Tulostetaan tulokset
    print("\nBalanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

    print("\nValmis!\n")


if __name__ == "__main__":
    main()
