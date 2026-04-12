import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter

def get_data_loaders(data_dir, batch_size=32):
    """
    Creates PyTorch DataLoaders for train, dev (validation), and eval sets.
    Implements preprocessing, augmentation, and class imbalance handling.
    """
    train_dir = os.path.join(data_dir, 'train')
    dev_dir = os.path.join(data_dir, 'val')
    eval_dir = os.path.join(data_dir, 'test')
    
    # Task 4.2: Data Preprocessing (Resize, Normalize) and Augmentation
    # Enhance robustness by applying color jitter, random flips, and rotation
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # Standard ImageNet means
                             std=[0.229, 0.224, 0.225])    # Standard ImageNet stds
    ])
    
    # Validation / Evaluation sets only need tensor conversion and normalization
    val_eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # Load Datasets using ImageFolder
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    dev_dataset = datasets.ImageFolder(root=dev_dir, transform=val_eval_transform)
    eval_dataset = datasets.ImageFolder(root=eval_dir, transform=val_eval_transform)
    
    # Dynamically compute class weights from the dataset
    # Formula: weight_i = total_samples / (num_classes * count_of_class_i)
    # This automatically adapts to any dataset changes (augmentation, new data)
    class_counts = Counter(train_dataset.targets)
    total = len(train_dataset.targets)
    num_classes = len(class_counts)
    class_weights = [total / (num_classes * class_counts[i]) for i in range(num_classes)]
    
    print(f"  Class distribution: {dict(class_counts)}")
    print(f"  Computed class weights: {[f'{w:.4f}' for w in class_weights]}")
    
    # Assign weight to each sample in the dataset based on its class
    sample_weights = [class_weights[target] for target in train_dataset.targets]
    
    # Following Option 2 (moderate augmentation), limit the epoch size 
    # so we don't heavily overfit the minority class. 
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True # Allows oversampling of minority class
    )
    
    # DataLoaders
    # Note: When using a custom sampler, we do not use `shuffle=True`
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    class_names = train_dataset.classes
    
    # Return class weights as a tensor for CrossEntropyLoss
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
    
    return train_loader, dev_loader, eval_loader, class_names, class_weights_tensor

if __name__ == "__main__":
    # Test dataloader creation and see balance
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "dataset", "LCC_FASD_processed")
    train_loader, dev_loader, eval_loader, classes, weights = get_data_loaders(data_dir, batch_size=32)
    print(f"Classes: {classes}")
    print(f"Loss weights: {weights}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Dev batches: {len(dev_loader)}")
    print(f"Eval batches: {len(eval_loader)}")
    
    # Check if sampler produces a balanced batch
    for images, labels in train_loader:
        print(f"Batch Label distribution: {Counter(labels.tolist())}")
        break  # Only check one batch
