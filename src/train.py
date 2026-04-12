import os
import argparse
import pickle

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from tqdm import tqdm

from dataset import get_data_loaders
from model import SimpleCNN, TransferResNet


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "LCC_FASD_processed")
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "liveness_model.pth")
DEFAULT_LABEL_ENCODER_PATH = os.path.join(PROJECT_ROOT, "label_encoder.pickle")
DEFAULT_HISTORY_PLOT_PATH = os.path.join(PROJECT_ROOT, "training_history.png")
DEFAULT_CONFUSION_PLOT_PATH = os.path.join(PROJECT_ROOT, "confusion_matrix_val.png")


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler=None, num_epochs=30, device="cuda", early_stop_patience=7):
    print(f"Starting training on device: {device}")
    print(f"  Epochs: {num_epochs} | Early stop patience: {early_stop_patience}")
    model = model.to(device)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_loss = float("inf")
    best_model_state = None
    epochs_without_improvement = 0
    final_labels = []
    final_preds = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]", leave=False)

        for inputs, labels in train_loop:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            train_loop.set_postfix(loss=f"{loss.item():.4f}")

        epoch_train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(epoch_train_loss)

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        val_loop = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Val]", leave=False)
        with torch.no_grad():
            for inputs, labels in val_loop:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)

                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_loader.dataset)
        val_acc = accuracy_score(all_labels, all_preds)
        current_lr = optimizer.param_groups[0]["lr"]

        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch + 1}/{num_epochs} -> "
            f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | LR: {current_lr:.6f}"
        )

        if scheduler is not None:
            scheduler.step(epoch_val_loss)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
            final_labels = list(all_labels)
            final_preds = list(all_preds)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stop_patience:
                print(f"\n[EARLY STOP] No improvement for {early_stop_patience} epochs. Stopping.")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Restored best model (val_loss={best_val_loss:.4f})")

    print("\nTraining Complete!")
    return model, history, final_labels, final_preds


def plot_history(history, output_path):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.legend(loc="upper right")

    plt.subplot(1, 2, 2)
    plt.plot(history["val_acc"], label="Val Accuracy", color="green")
    plt.title("Validation Accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("Epoch")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved {output_path}")


def evaluate_metrics(labels, preds, output_path):
    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="weighted", zero_division=0)
    recall = recall_score(labels, preds, average="weighted", zero_division=0)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)

    print("\n--- Validation Set Evaluation ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Spoof", "Real"], yticklabels=["Spoof", "Real"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix on Validation Set")
    plt.savefig(output_path)
    print(f"Saved {output_path}")


def build_model(model_type, num_classes):
    if model_type == "resnet":
        return TransferResNet(num_classes=num_classes), "resnet18"
    return SimpleCNN(num_classes=num_classes), "cnn_bn"


def save_checkpoint(model, model_type, class_names, model_out):
    checkpoint = {
        "architecture": model_type,
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "num_classes": len(class_names),
    }
    torch.save(checkpoint, model_out)
    print(f"Model checkpoint saved to {model_out}")


def save_label_encoder(class_names, output_path):
    label_encoder = {class_name: idx for idx, class_name in enumerate(class_names)}
    with open(output_path, "wb") as f:
        pickle.dump(label_encoder, f)
    print(f"Label encoder saved to {output_path}: {label_encoder}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the anti-spoofing model on the processed LCC_FASD dataset.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to the processed dataset directory.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training and validation.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Initial learning rate for Adam.")
    parser.add_argument("--model-type", choices=["resnet", "cnn"], default="resnet", help="Model architecture.")
    parser.add_argument("--early-stop-patience", type=int, default=7, help="Early stopping patience.")
    parser.add_argument("--model-out", default=DEFAULT_MODEL_PATH, help="Checkpoint output path.")
    parser.add_argument("--label-encoder-out", default=DEFAULT_LABEL_ENCODER_PATH, help="Label encoder output path.")
    parser.add_argument("--history-plot-out", default=DEFAULT_HISTORY_PLOT_PATH, help="Training history plot path.")
    parser.add_argument("--confusion-plot-out", default=DEFAULT_CONFUSION_PLOT_PATH, help="Confusion matrix plot path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.data_dir):
        print(f"Dataset not found at {args.data_dir}. Please run preprocess.py first.")
        raise SystemExit(1)

    print("Loading data...")
    train_loader, dev_loader, eval_loader, class_names, class_weights = get_data_loaders(args.data_dir, batch_size=args.batch_size)
    model, architecture_name = build_model(args.model_type, len(class_names))
    print(f"Initializing Model ({architecture_name})...")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    model, history, val_labels, val_preds = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=dev_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=args.epochs,
        device=device,
        early_stop_patience=args.early_stop_patience,
    )

    plot_history(history, args.history_plot_out)
    evaluate_metrics(val_labels, val_preds, args.confusion_plot_out)
    save_checkpoint(model, architecture_name, class_names, args.model_out)
    save_label_encoder(class_names, args.label_encoder_out)
