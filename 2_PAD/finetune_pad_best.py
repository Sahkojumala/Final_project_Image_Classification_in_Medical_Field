# finetune_pad_best.py

# paras versio (FocalLoss + WeightedSampling)

import os
import torch
import pandas as pd
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
import torch.nn as nn
import torch.nn.functional as F

from dataset import PADDataset
from models import MyModel
from args import get_args


# -----------------------------------------------------------
# FOCAL LOSS (with class weights)
# -----------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # class weights tensor
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def main():
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------------------------------------
    # 1. Lataa treenidata
    df = pd.read_csv("../../data/PAD-UFES-20/pad_train.csv")
    print("Kuvia fine-tuning treenissä:", len(df))

    # -----------------------------------------------------------
    # 2. Data augmentations
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    dataset = PADDataset(
        df,
        root_dir="../../data/PAD-UFES-20",
        transform=tf
    )

    # -----------------------------------------------------------
    # 3. WeightedRandomSampler — oversampling melanoma (class=1)
    class_counts = df["label"].value_counts().to_dict()
    weight_0 = 1.0 / class_counts[0]
    weight_1 = 1.0 / class_counts[1]

    sample_weights = [weight_1 if lbl == 1 else weight_0 for lbl in df["label"]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    loader = DataLoader(dataset, batch_size=16, sampler=sampler)

    # -----------------------------------------------------------
    # 4. Lataa HAM-mallin pohja (ilman FC)
    print("Ladataan HAM-featuret...")
    model = MyModel(args.backbone, num_classes=2).to(device)

    state = torch.load("../1_HAM/checkpoints/best_model_fold_1.pth", map_location=device)
    state_dict = state["model_state"]
    state_dict = {k: v for k, v in state_dict.items() if "fc" not in k}

    model.load_state_dict(state_dict, strict=False)

    # -----------------------------------------------------------
    # 5. Freeze: layer1–3 jäädytetään (vain layer4 + FC treenataan)
    for name, param in model.model.named_parameters():
        if ("layer4" not in name) and ("fc" not in name):
            param.requires_grad = False

    print("Koulutettavat parametrit:")
    for n, p in model.model.named_parameters():
        if p.requires_grad:
            print("  ", n)

    # -----------------------------------------------------------
    # 6. Focal Loss (painotettu)
    alpha = torch.tensor([1.0, 20.0]).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-5 #default 1e-4
    )

    # -----------------------------------------------------------
    # 7. Fine-tuning
    EPOCHS = 12 # default 12
    print("Aloitetaan BEST fine-tuning...")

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

    # -----------------------------------------------------------
    # 8. Tallenna BEST-malli
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/ham_to_pad_finetuned_best2.pth")

    print("\nBEST fine-tuning valmis!")
    print("Tiedosto: checkpoints/ham_to_pad_finetuned_best.pth")


if __name__ == "__main__":
    main()
