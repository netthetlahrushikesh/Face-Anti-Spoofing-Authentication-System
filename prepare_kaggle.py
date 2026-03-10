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

    # Combine model.py, dataset.py, and train.py into a single Jupyter Notebook
    print("Creating Kaggle notebook...")
    
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# LCC_FASD Liveness Detection Model Training\n",
                    "This notebook trains a PyTorch CNN to detect real vs spoofed faces from the LCC-FASD dataset.\n",
                    "Make sure to turn on **GPU T4x2** or **P100** Accelerator in Kaggle settings."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import torch\n",
                    "import torch.nn as nn\n",
                    "import torch.optim as optim\n",
                    "from torch.utils.data import DataLoader, WeightedRandomSampler\n",
                    "from torchvision import datasets, transforms\n",
                    "from tqdm import tqdm\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix\n",
                    "from collections import Counter\n",
                    "import pickle\n",
                    "\n",
                    "# ==========================================\n",
                    "# CONFIG (Change this path to the Kaggle Dataset Path!)\n",
                    "# ==========================================\n",
                    "DATA_DIR = \"/kaggle/input/lcc-fasd-processed\"\n",
                    "BATCH_SIZE = 64  # Increased for GPU\n",
                    "NUM_EPOCHS = 15\n",
                    "LEARNING_RATE = 0.001\n",
                    "\n",
                    "# Check GPU\n",
                    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                    "print(f\"Using device: {device}\")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# ==========================================\n",
                    "# 1. MODEL ARCHITECTURE\n",
                    "# ==========================================\n",
                    "class SimpleCNN(nn.Module):\n",
                    "    def __init__(self, num_classes=2):\n",
                    "        super(SimpleCNN, self).__init__()\n",
                    "        self.conv_layers = nn.Sequential(\n",
                    "            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),\n",
                    "            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),\n",
                    "            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),\n",
                    "            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)\n",
                    "        )\n",
                    "        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))\n",
                    "        self.fc_layers = nn.Sequential(\n",
                    "            nn.Flatten(),\n",
                    "            nn.Linear(256 * 7 * 7, 512), nn.ReLU(), nn.Dropout(0.5),\n",
                    "            nn.Linear(512, num_classes)\n",
                    "        )\n",
                    "        \n",
                    "    def forward(self, x):\n",
                    "        x = self.conv_layers(x)\n",
                    "        x = self.adaptive_pool(x)\n",
                    "        x = self.fc_layers(x)\n",
                    "        return x"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# ==========================================\n",
                    "# 2. DATA LOADER & WEIGHTED SAMPLER\n",
                    "# ==========================================\n",
                    "def get_data_loaders(data_dir, batch_size):\n",
                    "    train_dir = os.path.join(data_dir, 'train')\n",
                    "    dev_dir = os.path.join(data_dir, 'val')\n",
                    "    eval_dir = os.path.join(data_dir, 'test')\n",
                    "    \n",
                    "    train_transform = transforms.Compose([\n",
                    "        transforms.RandomHorizontalFlip(p=0.5),\n",
                    "        transforms.RandomRotation(degrees=15),\n",
                    "        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),\n",
                    "        transforms.ToTensor(),\n",
                    "        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n",
                    "    ])\n",
                    "    \n",
                    "    val_eval_transform = transforms.Compose([\n",
                    "        transforms.ToTensor(),\n",
                    "        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])\n",
                    "    ])\n",
                    "    \n",
                    "    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)\n",
                    "    dev_dataset = datasets.ImageFolder(root=dev_dir, transform=val_eval_transform)\n",
                    "    eval_dataset = datasets.ImageFolder(root=eval_dir, transform=val_eval_transform)\n",
                    "    \n",
                    "    class_counts = list(Counter(train_dataset.targets).values())\n",
                    "    num_samples = sum(class_counts)\n",
                    "    \n",
                    "    class_weights = [num_samples / class_counts[i] for i in range(len(class_counts))]\n",
                    "    sample_weights = [class_weights[target] for target in train_dataset.targets]\n",
                    "    \n",
                    "    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)\n",
                    "    \n",
                    "    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=2)\n",
                    "    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=2)\n",
                    "    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=2)\n",
                    "    \n",
                    "    # Exact weights we derived:\n",
                    "    loss_weights = [0.56, 4.84] \n",
                    "    class_weights_tensor = torch.tensor(loss_weights, dtype=torch.float)\n",
                    "    \n",
                    "    return train_loader, dev_loader, eval_loader, train_dataset.classes, class_weights_tensor"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# ==========================================\n",
                    "# 3. TRAINING LOOP\n",
                    "# ==========================================\n",
                    "if not os.path.exists(DATA_DIR):\n",
                    "    print(f\"Make sure you have uploaded the dataset and the path {DATA_DIR} is correct!\")\n",
                    "else:\n",
                    "    train_loader, dev_loader, eval_loader, classes, class_weights = get_data_loaders(DATA_DIR, BATCH_SIZE)\n",
                    "    print(f\"Classes: {classes}\")\n",
                    "    \n",
                    "    model = SimpleCNN(num_classes=len(classes)).to(device)\n",
                    "    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))\n",
                    "    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)\n",
                    "    \n",
                    "    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}\n",
                    "    for epoch in range(NUM_EPOCHS):\n",
                    "        model.train()\n",
                    "        running_loss = 0.0\n",
                    "        \n",
                    "        loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS} [Train]', leave=False)\n",
                    "        for inputs, labels in loop:\n",
                    "            inputs, labels = inputs.to(device), labels.to(device)\n",
                    "            optimizer.zero_grad()\n",
                    "            outputs = model(inputs)\n",
                    "            loss = criterion(outputs, labels)\n",
                    "            loss.backward()\n",
                    "            optimizer.step()\n",
                    "            running_loss += loss.item() * inputs.size(0)\n",
                    "            loop.set_postfix(loss=loss.item())\n",
                    "            \n",
                    "        epoch_loss = running_loss / len(train_loader.dataset)\n",
                    "        history['train_loss'].append(epoch_loss)\n",
                    "        \n",
                    "        model.eval()\n",
                    "        val_loss = 0.0\n",
                    "        all_preds = []\n",
                    "        all_labels = []\n",
                    "        \n",
                    "        with torch.no_grad():\n",
                    "            for inputs, labels in dev_loader:\n",
                    "                inputs, labels = inputs.to(device), labels.to(device)\n",
                    "                outputs = model(inputs)\n",
                    "                loss = criterion(outputs, labels)\n",
                    "                val_loss += loss.item() * inputs.size(0)\n",
                    "                \n",
                    "                _, preds = torch.max(outputs, 1)\n",
                    "                all_preds.extend(preds.cpu().numpy())\n",
                    "                all_labels.extend(labels.cpu().numpy())\n",
                    "                \n",
                    "        epoch_val_loss = val_loss / len(dev_loader.dataset)\n",
                    "        history['val_loss'].append(epoch_val_loss)\n",
                    "        val_acc = accuracy_score(all_labels, all_preds)\n",
                    "        history['val_acc'].append(val_acc)\n",
                    "        \n",
                    "        print(f\"Epoch {epoch+1}/{NUM_EPOCHS} -> Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.4f}\")\n",
                    "        \n",
                    "    # Save Model AND Label Encoder\n",
                    "    torch.save(model.state_dict(), \"liveness_model.pth\")\n",
                    "    print(\"Model saved as 'liveness_model.pth'\")\n",
                    "    \n",
                    "    le = {\"spoof\": 0, \"real\": 1}\n",
                    "    with open(\"label_encoder.pickle\", \"wb\") as f:\n",
                    "        pickle.dump(le, f)\n",
                    "    print(\"Label encoder saved as 'label_encoder.pickle'\")\n",
                    "    \n",
                    "    # Confusion Matrix\n",
                    "    cm = confusion_matrix(all_labels, all_preds)\n",
                    "    plt.figure(figsize=(6, 5))\n",
                    "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Spoof', 'Real'], yticklabels=['Spoof', 'Real'])\n",
                    "    plt.xlabel('Predicted')\n",
                    "    plt.ylabel('Actual')\n",
                    "    plt.title('Validation Confusion Matrix')\n",
                    "    plt.savefig('confusion_matrix.png')\n",
                    "    plt.show()"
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
                "version": "3.8.5"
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
