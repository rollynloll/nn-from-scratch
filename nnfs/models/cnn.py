import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self, in_channels, num_classes, conv_channels = [8, 16, 32], kernel_size = 3):
        super().__init__()
        self.name = "cnn"
        layers = []
        in_ch = in_channels

        for conv_ch in conv_channels:
            conv_layer = nn.Conv2d(in_ch, conv_ch, kernel_size=kernel_size, padding=1)
            layers.append(conv_layer)
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            in_ch = conv_ch

        self.conv_blocks = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        out = self.conv_blocks(x)
        out = self.global_pool(out)
        out = self.flatten(out)
        out = self.fc(out)

        return out

