# evaluate.py

import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize
from torchvision import transforms

from args import get_args
from dataset import HAMDataset
from models import MyModel
from utils import log, plot_confusion_matrix


def safe_metric(metric_fn, y_true, y_prob, num_classes):
    """
    Safely computes ROC-AUC or AP without crashing if a fold
    does not contain all classes.
    """
    try:
        y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
        return metric_fn(y_true_bin, y_prob, average="macro")
    except Exception:
        return float("nan")


def evaluate_fold(fold):
    args = get_args()
    os.makedirs(args.report_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths
    csv_path = os.path.join(args.csv_dir, f"val_fold{fold}.csv")
    ckpt_path = os.path.join(args.checkpoint_dir, f"best_model_fold_{fold}.pth")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Validation CSV not found: {csv_path}")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found for fold {fold}: {ckpt_path}\n"
            "Did you run training first?"
        )

    # Transforms
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    val_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Dataset & loader
    df = pd.read_csv(csv_path)
    dataset = HAMDataset(df, root_dir=args.csv_dir, transform=val_tf)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Load model
    model = MyModel(args.backbone, num_classes=args.num_classes).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()

    y_true = []
    y_prob = []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["img"].to(device)
            labels = batch["label"].cpu().numpy()

            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()

            y_true.extend(labels)
            y_prob.extend(probs)

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = np.argmax(y_prob, axis=1)

    # Metrics
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    roc_auc = safe_metric(
        roc_auc_score, y_true, y_prob, args.num_classes
    )
    avg_prec = safe_metric(
        average_precision_score, y_true, y_prob, args.num_classes
    )

    log(f"\n=== Evaluation for Fold {fold} ===", "cyan", bold=True)
    log(f"Balanced Accuracy: {bal_acc:.4f}", "green")
    log(f"ROC-AUC: {roc_auc}", "yellow")
    log(f"Avg Precision: {avg_prec}", "yellow")

    # Classification report
    log("\nClassification Report:", "magenta", bold=True)
    class_names = [f"Class {i}" for i in range(args.num_classes)]
    print(classification_report(y_true, y_pred, target_names=class_names))


    # Plot confusion matrix
    cm_path = os.path.join(args.report_dir, f"cm_fold{fold}.png")
    class_names = [f"Class {i}" for i in range(args.num_classes)]
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)


if __name__ == "__main__":
    for f in range(1, 6):
        evaluate_fold(f)
