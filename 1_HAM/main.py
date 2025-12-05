# main.py

import os
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms

from args import get_args
from dataset import HAMDataset
from models import MyModel
from trainer import train_model
from utils import log


def main():
    args = get_args()

    # ------------------------------------------------------------
    # LOG START
    # ------------------------------------------------------------
    log("\n==============================================", "cyan", bold=True)
    log("     Medical Image Classifier - Training", "cyan", bold=True)
    log("==============================================\n", "cyan", bold=True)

    # ------------------------------------------------------------
    # NORMALIZATION (default = ImageNet; can change via utils)
    # ------------------------------------------------------------
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # ------------------------------------------------------------
    # 5-FOLD CROSS VALIDATION
    # ------------------------------------------------------------
    for fold in range(1, 6):

        log(f"\n========== Training Fold {fold} ==========\n", "yellow", bold=True)

        train_csv = os.path.join(args.csv_dir, f"train_fold{fold}.csv")
        val_csv   = os.path.join(args.csv_dir, f"val_fold{fold}.csv")

        if not os.path.exists(train_csv):
            raise FileNotFoundError(f"Missing CSV: {train_csv}")

        if not os.path.exists(val_csv):
            raise FileNotFoundError(f"Missing CSV: {val_csv}")

        # --------------------------------------------------------
        # LOAD DATA
        # --------------------------------------------------------
        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)

        train_set = HAMDataset(train_df, args.csv_dir, transform=train_tf)
        val_set   = HAMDataset(val_df, args.csv_dir, transform=val_tf)

        log(f"Train samples: {len(train_set)},  Val samples: {len(val_set)}", "cyan")

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # --------------------------------------------------------
        # MODEL
        # --------------------------------------------------------
        model = MyModel(args.backbone, num_classes=args.num_classes)

        # --------------------------------------------------------
        # TRAIN
        # --------------------------------------------------------
        train_model(model, train_loader, val_loader, fold)

    log("\n✔ All 5 folds trained successfully!", "green", bold=True)


if __name__ == "__main__":
    main()
