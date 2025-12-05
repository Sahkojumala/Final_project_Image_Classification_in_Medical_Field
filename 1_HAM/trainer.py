# trainer.py

import time
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from utils import log, format_time, save_checkpoint, EarlyStopping

from args import get_args


def train_model(model, train_loader, val_loader, fold):
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Optimizer ja loss
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_metric = 0.0  # paras Balanced Accuracy
    log(f"\n[Fold {fold}] Starting training…", "cyan", bold=True)

    start_time = time.time()

    early_stopper = EarlyStopping(
        patience=args.patience,
        min_delta=args.min_delta
    )


    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # ---------------------------------------------------------
        # TRAINING LOOP
        # ---------------------------------------------------------
        model.train()
        running_loss = 0.0
        y_true_train = []
        y_pred_train = []

        for batch in train_loader:
            imgs = batch["img"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(outputs, 1)

            y_true_train.extend(labels.cpu().numpy())
            y_pred_train.extend(preds.cpu().numpy())

        train_acc = balanced_accuracy_score(y_true_train, y_pred_train)
        train_loss = running_loss / len(train_loader.dataset)

        # ---------------------------------------------------------
        # VALIDATION LOOP
        # ---------------------------------------------------------
        model.eval()
        val_loss = 0.0
        y_true_val = []
        y_pred_val = []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["img"].to(device)
                labels = batch["label"].to(device)

                outputs = model(imgs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * imgs.size(0)
                preds = torch.argmax(outputs, 1)

                y_true_val.extend(labels.cpu().numpy())
                y_pred_val.extend(preds.cpu().numpy())

        val_acc = balanced_accuracy_score(y_true_val, y_pred_val)
        val_loss /= len(val_loader.dataset)

        


        # ---------------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ---------------------------------------------------------
        best_metric, ckpt_path = save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            fold=fold,
            val_metric=val_acc,
            best_metric=best_metric,
            save_dir=args.checkpoint_dir,
            metric_name="BalancedAcc",
            mode="max",
        )

        # Early stopping check
        early_stopper.step(val_loss)

        if early_stopper.should_stop:
            log(f"Early stopping triggered at epoch {epoch+1}", color="red", bold=True)
            break

        # ---------------------------------------------------------
        # EPOCH REPORT
        # ---------------------------------------------------------
        epoch_time = format_time(time.time() - epoch_start)
        log(
            f"[Fold {fold}] Epoch {epoch}/{args.epochs} "
            f"- TrainLoss: {train_loss:.4f}, TrainBalAcc: {train_acc:.4f} "
            f"- ValLoss: {val_loss:.4f}, ValBalAcc: {val_acc:.4f} "
            f"- Time: {epoch_time}",
            color="yellow",
        )

    total_time = format_time(time.time() - start_time)
    log(f"[Fold {fold}] Training complete in {total_time}\n", "green", bold=True)
