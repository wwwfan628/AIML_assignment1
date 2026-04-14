from torch import nn
import torch


class LeNet5(nn.Module):
    def __init__(self, in_channels, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, kernel_size=5),   # 28x28 -> 24x24
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),      # 24x24 -> 12x12

            nn.Conv2d(6, 16, kernel_size=5),  # 12x12 -> 8x8
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2)       # 8x8 -> 4x4
        )

        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x




class LeNet5_Sigmoid(nn.Module):
    def __init__(self, in_channels, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, 5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.AvgPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.sigmoid(x)   # <-- ONLY change
        return x