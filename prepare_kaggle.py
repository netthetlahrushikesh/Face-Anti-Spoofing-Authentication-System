import shutil
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "dataset", "LCC_FASD_processed")
DEFAULT_ZIP_BASE = os.path.join(BASE_DIR, "LCC_FASD_Kaggle_Dataset")
DEFAULT_NOTEBOOK_PATH = os.path.join(BASE_DIR, "train_on_kaggle.ipynb")


def prepare_kaggle(dataset_dir=DEFAULT_DATASET_DIR, zip_base_path=DEFAULT_ZIP_BASE, notebook_path=DEFAULT_NOTEBOOK_PATH):
    print("Zipping dataset for Kaggle upload...")
    # Zip the processed dataset
    
    if not os.path.exists(zip_base_path + ".zip"):
        shutil.make_archive(zip_base_path, 'zip', dataset_dir)
        print(f"Created {zip_base_path}.zip")
    else:
        print(f"{zip_base_path}.zip already exists!")

    # Create the upgraded Kaggle notebook with all improvements
    print("Creating Kaggle notebook with TransferResNet + LR scheduling + early stopping...")
    
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# LiveAuth — Liveness Detection Model Training\n",
                    "This notebook trains a **TransferResNet** (ResNet-18 pretrained on ImageNet) to detect real vs spoofed faces.\n",
                    "\n",
                    "### Features:\n",
                    "- **TransferResNet** (ResNet-18 with frozen early layers)\n",
                    "- **SimpleCNN with BatchNorm** (alternative lighter model)\n",
                    "- **ReduceLROnPlateau** — halves LR when val_loss stalls\n",
                    "- **Early stopping** — stops training when no improvement for N epochs\n",
                    "- **Dynamic class weights** — computed from actual dataset distribution\n",
                    "- **Label smoothing** (0.1) for better calibrated predictions\n",
                    "\n",
                    "### Setup:\n",
                    "1. Upload `LCC_FASD_Kaggle_Dataset.zip` as a Kaggle Dataset\n",
                    "2. Turn on **GPU T4x2** or **P100** in Kaggle Settings → Accelerator\n",
                    "3. Run all cells\n",
                    "4. Download `liveness_model.pth` and `label_encoder.pickle` from the output"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import pickle\n",
                    "import torch\n",
                    "import torch.nn as nn\n",
                    "import torch.optim as optim\n",
                    "from torch.utils.data import DataLoader, WeightedRandomSampler\n",
                    "from torchvision import datasets, transforms\n",
                    "from torchvision.models import resnet18, ResNet18_Weights\n",
                    "from tqdm import tqdm\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix\n",
                    "from collections import Counter\n",
                    "\n",
                    "# ==========================================\n",
                    "# CONFIG\n",
                    "# ==========================================\n",
                    "DATA_DIR = \"/kaggle/input/lcc-fasd-processed\"  # Change this to your dataset path\n",
                    "MODEL_TYPE = \"resnet\"    # 'resnet' (TransferResNet) or 'cnn' (SimpleCNN with BatchNorm)\n",
                    "BATCH_SIZE = 64          # Larger batch for GPU\n",
                    "NUM_EPOCHS = 30          # Early stopping will end sooner if no improvement\n",
                    "LEARNING_RATE = 0.001\n",
                    "EARLY_STOP_PATIENCE = 7\n",
                    "\n",
                    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                    "print(f\"Using device: {device}\")\n",
                    "if device.type == 'cuda':\n",
                    "    print(f\"GPU: {torch.cuda.get_device_name(0)}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Model Architectures"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "class SimpleCNN(nn.Module):\n",
                    "    \"\"\"Custom CNN with BatchNorm for stable training.\"\"\"\n",
                    "    def __init__(self, num_classes=2):\n",
                    "        super(SimpleCNN, self).__init__()\n",
                    "        self.conv_layers = nn.Sequential(\n",
                    "            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),\n",
                    "            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),\n",
                    "            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),\n",
                    "            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2)\n",
                    "        )\n",
                    "        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))\n",
                    "        self.fc_layers = nn.Sequential(\n",
                    "            nn.Flatten(),\n",
                    "            nn.Linear(256 * 7 * 7, 512), nn.ReLU(), nn.Dropout(0.5),\n",
                    "            nn.Linear(512, num_classes)\n",
                    "        )\n",
                    "    def forward(self, x):\n",
                    "        return self.fc_layers(self.adaptive_pool(self.conv_layers(x)))\n",
                    "\n",
                    "\n",
                    "class TransferResNet(nn.Module):\n",
                    "    \"\"\"ResNet-18 pretrained on ImageNet with frozen early layers.\"\"\"\n",
                    "    def __init__(self, num_classes=2, pretrained=True):\n",
                    "        super(TransferResNet, self).__init__()\n",
                    "        weights = ResNet18_Weights.DEFAULT if pretrained else None\n",
                    "        self.model = resnet18(weights=weights)\n",
                    "        # Freeze early layers\n",
                    "        for param in list(self.model.parameters())[:-20]:\n",
                    "            param.requires_grad = False\n",
                    "        num_ftrs = self.model.fc.in_features\n",
                    "        self.model.fc = nn.Sequential(\n",
                    "            nn.Dropout(0.3),\n",
                    "            nn.Linear(num_ftrs, num_classes)\n",
                    "        )\n",
                    "    def forward(self, x):\n",
                    "        return self.model(x)\n",
                    "\n",
                    "\n",
                    "# Select model\n",
                    "if MODEL_TYPE == 'resnet':\n",
                    "    model = TransferResNet(num_classes=2).to(device)\n",
                    "    print(\"Using TransferResNet (ResNet-18)\")\n",
                    "else:\n",
                    "    model = SimpleCNN(num_classes=2).to(device)\n",
                    "    print(\"Using SimpleCNN with BatchNorm\")\n",
                    "\n",
                    "# Print parameter count\n",
                    "total_params = sum(p.numel() for p in model.parameters())\n",
                    "trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)\n",
                    "print(f\"Total params: {total_params:,} | Trainable: {trainable_params:,}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Data Loading with Dynamic Class Weights"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "train_dir = os.path.join(DATA_DIR, 'train')\n",
                    "dev_dir = os.path.join(DATA_DIR, 'val')\n",
                    "eval_dir = os.path.join(DATA_DIR, 'test')\n",
                    "\n",
                    "train_transform = transforms.Compose([\n",
                    "    transforms.RandomHorizontalFlip(p=0.5),\n",
                    "    transforms.RandomRotation(degrees=15),\n",
                    "    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),\n",
                    "    transforms.ToTensor(),\n",
                    "    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n",
                    "])\n",
                    "\n",
                    "val_eval_transform = transforms.Compose([\n",
                    "    transforms.ToTensor(),\n",
                    "    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n",
                    "])\n",
                    "\n",
                    "train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)\n",
                    "dev_dataset = datasets.ImageFolder(root=dev_dir, transform=val_eval_transform)\n",
                    "eval_dataset = datasets.ImageFolder(root=eval_dir, transform=val_eval_transform)\n",
                    "\n",
                    "# Dynamic class weights\n",
                    "class_counts = Counter(train_dataset.targets)\n",
                    "total = len(train_dataset.targets)\n",
                    "num_cls = len(class_counts)\n",
                    "class_weights = [total / (num_cls * class_counts[i]) for i in range(num_cls)]\n",
                    "\n",
                    "print(f\"Classes: {train_dataset.classes}\")\n",
                    "print(f\"class_to_idx: {train_dataset.class_to_idx}\")\n",
                    "print(f\"Class distribution: {dict(class_counts)}\")\n",
                    "print(f\"Computed class weights: {[f'{w:.4f}' for w in class_weights]}\")\n",
                    "\n",
                    "# Weighted sampler for balanced training\n",
                    "sample_weights = [class_weights[t] for t in train_dataset.targets]\n",
                    "sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)\n",
                    "\n",
                    "train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2)\n",
                    "dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)\n",
                    "eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)\n",
                    "\n",
                    "class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)\n",
                    "print(f\"\\nTrain batches: {len(train_loader)} | Val batches: {len(dev_loader)} | Test batches: {len(eval_loader)}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Training with LR Scheduling + Early Stopping"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)\n",
                    "optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)\n",
                    "scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)\n",
                    "\n",
                    "history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'lr': []}\n",
                    "best_val_loss = float('inf')\n",
                    "epochs_without_improvement = 0\n",
                    "best_model_state = None\n",
                    "\n",
                    "print(f\"Training {MODEL_TYPE} for up to {NUM_EPOCHS} epochs (early stop patience={EARLY_STOP_PATIENCE})\")\n",
                    "print(\"=\" * 80)\n",
                    "\n",
                    "for epoch in range(NUM_EPOCHS):\n",
                    "    # --- Train ---\n",
                    "    model.train()\n",
                    "    running_loss = 0.0\n",
                    "    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS} [Train]', leave=False)\n",
                    "    for inputs, labels in loop:\n",
                    "        inputs, labels = inputs.to(device), labels.to(device)\n",
                    "        optimizer.zero_grad()\n",
                    "        outputs = model(inputs)\n",
                    "        loss = criterion(outputs, labels)\n",
                    "        loss.backward()\n",
                    "        optimizer.step()\n",
                    "        running_loss += loss.item() * inputs.size(0)\n",
                    "        loop.set_postfix(loss=loss.item())\n",
                    "    epoch_loss = running_loss / len(train_loader.dataset)\n",
                    "    history['train_loss'].append(epoch_loss)\n",
                    "\n",
                    "    # --- Validate ---\n",
                    "    model.eval()\n",
                    "    val_loss = 0.0\n",
                    "    all_preds, all_labels = [], []\n",
                    "    with torch.no_grad():\n",
                    "        for inputs, labels in dev_loader:\n",
                    "            inputs, labels = inputs.to(device), labels.to(device)\n",
                    "            outputs = model(inputs)\n",
                    "            loss = criterion(outputs, labels)\n",
                    "            val_loss += loss.item() * inputs.size(0)\n",
                    "            _, preds = torch.max(outputs, 1)\n",
                    "            all_preds.extend(preds.cpu().numpy())\n",
                    "            all_labels.extend(labels.cpu().numpy())\n",
                    "\n",
                    "    epoch_val_loss = val_loss / len(dev_loader.dataset)\n",
                    "    val_acc = accuracy_score(all_labels, all_preds)\n",
                    "    current_lr = optimizer.param_groups[0]['lr']\n",
                    "    \n",
                    "    history['val_loss'].append(epoch_val_loss)\n",
                    "    history['val_acc'].append(val_acc)\n",
                    "    history['lr'].append(current_lr)\n",
                    "\n",
                    "    print(f\"Epoch {epoch+1}/{NUM_EPOCHS} -> Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {current_lr:.6f}\")\n",
                    "\n",
                    "    # Step scheduler\n",
                    "    scheduler.step(epoch_val_loss)\n",
                    "\n",
                    "    # Early stopping\n",
                    "    if epoch_val_loss < best_val_loss:\n",
                    "        best_val_loss = epoch_val_loss\n",
                    "        epochs_without_improvement = 0\n",
                    "        best_model_state = model.state_dict().copy()\n",
                    "    else:\n",
                    "        epochs_without_improvement += 1\n",
                    "        if epochs_without_improvement >= EARLY_STOP_PATIENCE:\n",
                    "            print(f\"\\n[EARLY STOP] No improvement for {EARLY_STOP_PATIENCE} epochs.\")\n",
                    "            break\n",
                    "\n",
                    "# Restore best model\n",
                    "if best_model_state is not None:\n",
                    "    model.load_state_dict(best_model_state)\n",
                    "    print(f\"\\nRestored best model (val_loss={best_val_loss:.4f})\")\n",
                    "\n",
                    "print(\"Training Complete!\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Training History Plot"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 3, figsize=(16, 4))\n",
                    "\n",
                    "axes[0].plot(history['train_loss'], label='Train Loss')\n",
                    "axes[0].plot(history['val_loss'], label='Val Loss')\n",
                    "axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch'); axes[0].legend()\n",
                    "\n",
                    "axes[1].plot(history['val_acc'], label='Val Accuracy', color='green')\n",
                    "axes[1].set_title('Validation Accuracy'); axes[1].set_xlabel('Epoch'); axes[1].legend()\n",
                    "\n",
                    "axes[2].plot(history['lr'], label='Learning Rate', color='orange')\n",
                    "axes[2].set_title('Learning Rate Schedule'); axes[2].set_xlabel('Epoch'); axes[2].legend()\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.savefig('training_history.png', dpi=150)\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Evaluation — Validation Set Metrics + Confusion Matrix"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Re-evaluate on best model\n",
                    "model.eval()\n",
                    "all_preds, all_labels = [], []\n",
                    "with torch.no_grad():\n",
                    "    for inputs, labels in dev_loader:\n",
                    "        inputs, labels = inputs.to(device), labels.to(device)\n",
                    "        outputs = model(inputs)\n",
                    "        _, preds = torch.max(outputs, 1)\n",
                    "        all_preds.extend(preds.cpu().numpy())\n",
                    "        all_labels.extend(labels.cpu().numpy())\n",
                    "\n",
                    "acc = accuracy_score(all_labels, all_preds)\n",
                    "precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)\n",
                    "recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)\n",
                    "f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)\n",
                    "\n",
                    "print(f\"Accuracy:  {acc:.4f}\")\n",
                    "print(f\"Precision: {precision:.4f}\")\n",
                    "print(f\"Recall:    {recall:.4f}\")\n",
                    "print(f\"F1 Score:  {f1:.4f}\")\n",
                    "\n",
                    "# Confusion Matrix\n",
                    "cm = confusion_matrix(all_labels, all_preds)\n",
                    "class_names = train_dataset.classes  # ['real', 'spoof']\n",
                    "plt.figure(figsize=(6, 5))\n",
                    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)\n",
                    "plt.xlabel('Predicted'); plt.ylabel('Actual')\n",
                    "plt.title(f'Confusion Matrix (Val Acc={acc:.4f})')\n",
                    "plt.savefig('confusion_matrix.png', dpi=150)\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Evaluate on Test Set"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Evaluate on held-out test set\n",
                    "model.eval()\n",
                    "test_preds, test_labels = [], []\n",
                    "with torch.no_grad():\n",
                    "    for inputs, labels in eval_loader:\n",
                    "        inputs, labels = inputs.to(device), labels.to(device)\n",
                    "        outputs = model(inputs)\n",
                    "        _, preds = torch.max(outputs, 1)\n",
                    "        test_preds.extend(preds.cpu().numpy())\n",
                    "        test_labels.extend(labels.cpu().numpy())\n",
                    "\n",
                    "test_acc = accuracy_score(test_labels, test_preds)\n",
                    "test_f1 = f1_score(test_labels, test_preds, average='weighted', zero_division=0)\n",
                    "print(f\"\\nTest Set Accuracy: {test_acc:.4f}\")\n",
                    "print(f\"Test Set F1 Score: {test_f1:.4f}\")\n",
                    "\n",
                    "# Test Confusion Matrix\n",
                    "cm_test = confusion_matrix(test_labels, test_preds)\n",
                    "plt.figure(figsize=(6, 5))\n",
                    "sns.heatmap(cm_test, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)\n",
                    "plt.xlabel('Predicted'); plt.ylabel('Actual')\n",
                    "plt.title(f'Test Confusion Matrix (Acc={test_acc:.4f})')\n",
                    "plt.savefig('confusion_matrix_test.png', dpi=150)\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Save Model & Label Encoder\n",
                    "Download these two files and place them in the project root directory."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Save model weights\n",
                    "torch.save(model.state_dict(), 'liveness_model.pth')\n",
                    "print(\"Saved: liveness_model.pth\")\n",
                    "\n",
                    "# Save label encoder matching ImageFolder's class ordering\n",
                    "# ImageFolder sorts alphabetically: {'real': 0, 'spoof': 1}\n",
                    "le = {cls_name: idx for cls_name, idx in train_dataset.class_to_idx.items()}\n",
                    "print(f\"Label encoder: {le}\")\n",
                    "\n",
                    "with open('label_encoder.pickle', 'wb') as f:\n",
                    "    pickle.dump(le, f)\n",
                    "print(\"Saved: label_encoder.pickle\")\n",
                    "\n",
                    "print(\"\\n\" + \"=\" * 60)\n",
                    "print(\"DONE! Download these files from the Output tab:\")\n",
                    "print(\"  1. liveness_model.pth\")\n",
                    "print(\"  2. label_encoder.pickle\")\n",
                    "print(\"  3. training_history.png\")\n",
                    "print(\"  4. confusion_matrix.png\")\n",
                    "print(\"\\nPlace liveness_model.pth and label_encoder.pickle\")\n",
                    "print(\"in the project root folder to use with LiveAuth.\")\n",
                    "print(\"=\" * 60)"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open(notebook_path, "w") as f:
        json.dump(notebook_content, f, indent=4)
        
    print(f"Created notebook at {notebook_path}")

if __name__ == "__main__":
    prepare_kaggle()
