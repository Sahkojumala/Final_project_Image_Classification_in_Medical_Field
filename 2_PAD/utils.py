# utils.py

# tarvitaan vain jos haluat mm. confusion matrixin tai early stoppingin

import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from termcolor import colored
from colorama import init as colorama_init

colorama_init()


# ----------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------
def log(msg, color="cyan", bold=False):
    """Print colored log messages."""
    attrs = ["bold"] if bold else []
    print(colored(msg, color, attrs=attrs))


# ----------------------------------------------------------------------
# TIMER / TIME FORMATTING
# ----------------------------------------------------------------------
def format_time(seconds):
    """Convert seconds into H:M:S format."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ----------------------------------------------------------------------
# CHECKPOINT MANAGEMENT
# ----------------------------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    epoch,
    fold,
    val_metric,
    best_metric,
    save_dir,
    metric_name="BalancedAcc",
    mode="max",
):
    """
    Saves a checkpoint if val_metric improves.
    Returns updated best_metric and checkpoint path (timestamped).
    """

    # Tarkistetaan paraneeko metriikka
    improve = (val_metric > best_metric) if mode == "max" else (val_metric < best_metric)

    if not improve:
        return best_metric, None

    # Luodaan kansio jos ei ole
    os.makedirs(save_dir, exist_ok=True)

    # Timestamp muotoa 20250218-141530
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    # 1) Arkistotiedosto, jossa kaikki info mukana
    filename_ts = f"best_model_fold_{fold}_balacc_{val_metric:.4f}_epoch{epoch}_{timestamp}.pth"
    ckpt_path_ts = os.path.join(save_dir, filename_ts)

    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_metric": val_metric,
        },
        ckpt_path_ts,
    )

    # 2) Alias-tiedosto, jonka nimi pysyy samana (evaluate.py:lle)
    alias_path = os.path.join(save_dir, f"best_model_fold_{fold}.pth")

    # Kopioidaan viimeisin paras malli tähän "vakionimeen"
    import shutil
    shutil.copyfile(ckpt_path_ts, alias_path)

    log(
        f"[Fold {fold}] ✔ New best {metric_name}: {val_metric:.4f} → "
        f"Checkpoint saved: {os.path.basename(ckpt_path_ts)}",
        color="green",
        bold=True,
    )

    # Palautetaan paras metriikka ja timestampillinen polku
    return val_metric, ckpt_path_ts


    

def load_checkpoint(model, optimizer, ckpt_path, device="cpu"):
    """
    Loads checkpoint for evaluation or resume.
    Returns: epoch, val_metric
    """

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    log(f"✔ Loaded checkpoint: {ckpt_path}", color="green")
    return ckpt["epoch"], ckpt["val_metric"]


# ----------------------------------------------------------------------
# DATASET STATISTICS
# ----------------------------------------------------------------------
def estimate_mean_std(dataset, batch_size=32):
    """
    Compute dataset mean & std (RGB).
    Used once per dataset.

    Returns:
        mean: [R,G,B]
        std:  [R,G,B]
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mean = 0.0
    std = 0.0
    total = 0

    for batch in loader:
        images = batch["img"]
        b = images.size(0)
        images = images.view(b, 3, -1)

        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total += b

    mean /= total
    std /= total

    return mean.tolist(), std.tolist()


# ----------------------------------------------------------------------
# CONFUSION MATRIX PLOT
# ----------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """
    Saves a confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()

    plt.xticks(np.arange(len(class_names)), class_names, rotation=45)
    plt.yticks(np.arange(len(class_names)), class_names)

    plt.xlabel("Predicted")
    plt.ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    log(f"✔ Confusion matrix saved to {save_path}", color="yellow")


class EarlyStopping:
    """
    Keskeyttää treenaamisen, jos validoituminen ei parane
    'patience' epochin aikana.
    """

    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
            return

        # Jos val-loss ei ole parantunut
        if val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            # Parani → nollataan laskuri
            self.best_loss = val_loss
            self.counter = 0



