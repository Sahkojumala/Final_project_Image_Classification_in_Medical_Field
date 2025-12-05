# models.py

# ResNet-malli 

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights


class MyModel(nn.Module):
    def __init__(self, backbone='resnet18', num_classes=7):
        super(MyModel, self).__init__()

        # Lataa esikoulutettu ResNet
        if backbone == "resnet18":
            weights = ResNet18_Weights.IMAGENET1K_V1
            backbone_model = models.resnet18(weights=weights)
        elif backbone == "resnet34":
            weights = ResNet34_Weights.IMAGENET1K_V1
            backbone_model = models.resnet34(weights=weights)
        else:
            weights = ResNet50_Weights.IMAGENET1K_V1
            backbone_model = models.resnet50(weights=weights)

        # Aseta malliksi
        self.model = backbone_model

        # Korvataan viimeinen fully-connected -kerros
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
