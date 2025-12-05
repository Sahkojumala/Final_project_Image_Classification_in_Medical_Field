# finetune_pad.py

# Fine-tuning

import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn as nn

from dataset import PADDataset     # sinun dataset.py:ssä
from models import MyModel         # sinun models.py:ssä
from args import get_args

def main():
    args = get_args()

    # -----------------------------------------------------------
    # 1. Laitevalinta (GPU jos mahdollista)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------------------------------------
    # 2. Lue PAD-UFES-20 treenidata
    df = pd.read_csv("../../data/PAD-UFES-20/pad_train.csv")
    print("Kuvia fine-tuning treenissä:", len(df))

    # -----------------------------------------------------------
    # 3. Transformit (pieni augmentaatio)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # -----------------------------------------------------------
    # 4. Dataset ja dataloader
    dataset = PADDataset(
        df,
        root_dir="../../data/PAD-UFES-20",
        transform=tf
    )
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # -----------------------------------------------------------
    # 5. Lataa 2-luokkainen malli
    print("Ladataan 2-luokkainen ResNet18...")
    model = MyModel(args.backbone, num_classes=2).to(device)

    # -----------------------------------------------------------
    # 6. Lataa HAM-mallin featuret (EI FC-kerrosta)
    print("Ladataan HAM-mallin painot (featuret)...")
    state = torch.load("../1_HAM/checkpoints/best_model_fold_1.pth",
                       map_location=device)
    state_dict = state["model_state"]

    # poistetaan FC-kerros (koska 7 → 2 luokkaa)
    state_dict = {k: v for k, v in state_dict.items() if "fc" not in k}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Puuttuvat avaimet:", missing)
    print("Ylimääräiset avaimet:", unexpected)

    # -----------------------------------------------------------
    # 7. FREEZE: lukitaan ensimmäiset kerrokset

    # Koulutetaan vain viimeiset kerrokset
    print("Lukitaan kerrokset: layer1, layer2, layer3 ...")
    for name, param in model.model.named_parameters():
        if ("layer4" not in name) and ("fc" not in name):
            param.requires_grad = False

    # Tarkistus
    trainable = [n for n, p in model.model.named_parameters() if p.requires_grad]
    print("Koulutettavat parametrit:")
    for t in trainable:
        print("  ", t)

    # -----------------------------------------------------------
    # 8. Optimizer + Loss
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4
    )

    # -----------------------------------------------------------
    # 9. Koulutus
    EPOCHS = 10
    print("Aloitetaan fine-tuning...")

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

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

    # -----------------------------------------------------------
    # 10. Tallenna fine-tuned malli
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(),
               "checkpoints/ham_to_pad_finetuned.pth")

    print("\nFine-tuning valmis! Malli tallennettu:")
    print("checkpoints/ham_to_pad_finetuned.pth")


if __name__ == "__main__":
    main()
