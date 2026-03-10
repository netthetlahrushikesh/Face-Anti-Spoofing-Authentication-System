import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataset import get_data_loaders
from model import SimpleCNN, TransferResNet
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "LCC_FASD_processed")
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "liveness_model.pth")
DEFAULT_LABEL_ENCODER_PATH = os.path.join(PROJECT_ROOT, "label_encoder.pickle")
DEFAULT_HISTORY_PLOT_PATH = os.path.join(PROJECT_ROOT, "training_history.png")
DEFAULT_CONFUSION_PLOT_PATH = os.path.join(PROJECT_ROOT, "confusion_matrix_val.png")

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10, device='cuda'):
    print(f"Starting training on device: {device}")
    model = model.to(device)
    
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        # Training loop
        loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]', leave=False)
        for inputs, labels in loop:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            loop.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)
        
        # Validation loop (Task 4.2 Mid-1: Evaluate initial performance on validation set)
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]', leave=False)
            for inputs, labels in val_loop:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        epoch_val_loss = val_loss / len(val_loader.dataset)
        history['val_loss'].append(epoch_val_loss)
        
        val_acc = accuracy_score(all_labels, all_preds)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{num_epochs} -> Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
    print("\nTraining Complete!")
    return model, history, all_labels, all_preds

def plot_history(history, output_path):
    # Plot training & validation loss values
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')

    # Plot validation accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Val Accuracy', color='green')
    plt.title('Validation Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved {output_path}")

def evaluate_metrics(labels, preds, output_path):
    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average='weighted', zero_division=0)
    recall = recall_score(labels, preds, average='weighted', zero_division=0)
    f1 = f1_score(labels, preds, average='weighted', zero_division=0)
    
    print("\n--- Initial Validation Set Evaluation ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Spoof', 'Real'], yticklabels=['Spoof', 'Real'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix on Validation Set')
    plt.savefig(output_path)
    print(f"Saved {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the anti-spoofing model on the processed LCC_FASD dataset.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to the processed dataset directory.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training and validation.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate for Adam.")
    parser.add_argument("--model-out", default=DEFAULT_MODEL_PATH, help="Where to save the trained model state dict.")
    parser.add_argument("--label-encoder-out", default=DEFAULT_LABEL_ENCODER_PATH, help="Where to save the label encoder pickle.")
    parser.add_argument("--history-plot-out", default=DEFAULT_HISTORY_PLOT_PATH, help="Where to save the training history plot.")
    parser.add_argument("--confusion-plot-out", default=DEFAULT_CONFUSION_PLOT_PATH, help="Where to save the validation confusion matrix.")
    return parser.parse_args()

if __name__ == "__main__":
    # Task 4.2: Begin model training and evaluate initial model performance
    args = parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if os.path.exists(args.data_dir):
        print("Loading data...")
        train_loader, dev_loader, eval_loader, classes, class_weights = get_data_loaders(args.data_dir, batch_size=args.batch_size)
        
        print("Initializing Model...")
        model = SimpleCNN(num_classes=len(classes))
        
        # Apply class weights to loss function (Option 2 recommendation)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        
        model, history, val_labels, val_preds = train_model(
            model=model, 
            train_loader=train_loader, 
            val_loader=dev_loader, 
            criterion=criterion, 
            optimizer=optimizer, 
            num_epochs=args.epochs, 
            device=device
        )
        
        # Plot evaluation history and metrics
        plot_history(history, args.history_plot_out)
        evaluate_metrics(val_labels, val_preds, args.confusion_plot_out)
        
        # Save model
        torch.save(model.state_dict(), args.model_out)
        print(f"Model saved to {args.model_out}")
        
        # Save Label Encoder for the web app
        import pickle
        le = {"spoof": 0, "real": 1} # based on ImageFolder sorting
        with open(args.label_encoder_out, "wb") as f:
            pickle.dump(le, f)
        print(f"Label encoder saved to {args.label_encoder_out}")
        
    else:
        print(f"Dataset not found at {args.data_dir}. Please run preprocess.py first.")
