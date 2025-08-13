import torch
import torch.nn as nn


class MicroCNN(nn.Module):
    def __init__(self, num_classes=53):
        super(MicroCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),  # (32, 224, 224)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4, stride=2),  # (32, 111, 111)

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # (64,111, 111)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4, stride=2),  # (64,55 ,55 )

            # 新加一层卷积 + 激活 + 池化
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # (128, 55, 55)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # (128, 27, 27)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(128 * 27 * 27, 256),  # 注意这里输入维度要改
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
