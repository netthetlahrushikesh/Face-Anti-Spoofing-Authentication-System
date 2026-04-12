import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class SimpleCNN(nn.Module):
    """
    Custom CNN Architecture for Face Anti-Spoofing.
    Task 4.2: Design and implement CNN architecture
    """
    def __init__(self, num_classes=2): # Binary classification: Real vs Spoof
        super(SimpleCNN, self).__init__()
        
        # Input size: 3 x 224 x 224
        # Conv → BatchNorm → ReLU → Pool (standard pattern for stable training)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32 x 112 x 112
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 64 x 56 x 56
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 128 x 28 x 28
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 256 x 14 x 14
        )
        
        # Adaptive pooling to ensure fixed output before fully connected layer
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7)) # 256 x 7 x 7
        
        # Classification head
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.5), # Prevent over-fitting
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.conv_layers(x)
        pooled = self.adaptive_pool(features)
        output = self.fc_layers(pooled)
        return output

class SimpleCNNLegacy(nn.Module):
    """
    Original SimpleCNN without BatchNorm — for loading older .pth files
    trained before the BatchNorm upgrade.
    """
    def __init__(self, num_classes=2):
        super(SimpleCNNLegacy, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.conv_layers(x)
        pooled = self.adaptive_pool(features)
        output = self.fc_layers(pooled)
        return output

class TransferResNet(nn.Module):
    """
    Transfer Learning Model (ResNet-18) for Mid-2,
    provided early as requested in evaluation report.
    """
    def __init__(self, num_classes=2, pretrained=True):
        super(TransferResNet, self).__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        
        # Load the base model
        self.model = resnet18(weights=weights)
        
        # Freeze early layers to retain visual features
        for param in list(self.model.parameters())[:-20]:
            param.requires_grad = False
            
        # Replace the fully connected layer 
        # (original resnet18 fc has in_features=512)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    # Test model instantiation
    model_cnn = SimpleCNN()
    model_resnet = TransferResNet()
    
    # Test forward pass with dummy tensor
    dummy_input = torch.randn(1, 3, 224, 224)
    out_cnn = model_cnn(dummy_input)
    out_resnet = model_resnet(dummy_input)
    
    print(f"CNN output shape: {out_cnn.shape}")
    print(f"ResNet output shape: {out_resnet.shape}")
