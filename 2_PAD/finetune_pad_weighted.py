# finetune_pad_weighted.py

# weighted cross entropy -versio

import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn as nn

from dataset import PADDataset
from models import MyModel
from args import get_args

def main():
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    df = pd.read_csv("../../data/PAD-UFES-20/pad_train.csv")
    print("Kuvia fine-tuning treenissä:", len(df))

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    dataset = PADDataset(
        df,
        root_dir="../../data/PAD-UFES-20",
        transform=tf
    )
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = MyModel(args.backbone, num_classes=2).to(device)

    print("Ladataan HAM-mallin featuret...")
    state = torch.load("../1_HAM/checkpoints/best_model_fold_1.pth",
                       map_location=device)
    state_dict = state["model_state"]
    state_dict = {k: v for k, v in state_dict.items() if "fc" not in k}
    model.load_state_dict(state_dict, strict=False)

    # Freeze everything except layer4 + fc
    for name, param in model.model.named_parameters():
        if ("layer4" not in name) and ("fc" not in name):
            param.requires_grad = False

    # 🔥 Weighted loss balancing
    weights = torch.tensor([1.0, 20.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4
    )

    EPOCHS = 10
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in loader:
            img = batch["img"].to(device)
            label = batch["label"].to(device)

            out = model(img)
            loss = criterion(out, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {total_loss/len(loader):.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(),
               "checkpoints/ham_to_pad_finetuned_weighted.pth")

    print("Weighted fine-tuning valmis!")


if __name__ == "__main__":
    main()
