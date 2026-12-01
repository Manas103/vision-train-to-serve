"""ResNet-18 in PyTorch, written out so the Keras version (models_keras.py) can mirror it layer for layer.

Parameter names match torchvision's resnet18, so ImageNet weights load directly, and the
test suite checks this module against torchvision's on the same weights. Input: float32
NCHW in [0, 1]; ImageNet mean/std normalization is the first operation inside the model,
so every exported runtime takes the same input.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .data import MEAN, NUM_CLASSES, STD


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


class ResNet18(nn.Module):
    WIDTHS = (64, 128, 256, 512)

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        cin = 64
        for i, w in enumerate(self.WIDTHS):
            stride = 1 if i == 0 else 2
            setattr(self, f"layer{i + 1}", nn.Sequential(BasicBlock(cin, w, stride), BasicBlock(w, w, 1)))
            cin = w
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        # zero-init the last BN of each residual branch: each block starts as identity
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def features(self, x):
        x = (x - self.mean) / self.std
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return torch.flatten(self.avgpool(x), 1)

    def forward(self, x):
        return self.fc(self.features(x))


def build(pretrained: bool, num_classes: int = NUM_CLASSES) -> ResNet18:
    """From scratch, or with torchvision's ImageNet-1k weights for everything but the head."""
    model = ResNet18(num_classes)
    if pretrained:
        from torchvision.models import ResNet18_Weights, resnet18

        sd = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert set(missing) == {"fc.weight", "fc.bias"} and not unexpected, (missing, unexpected)
    return model


def bn_layers(model: nn.Module) -> list[nn.BatchNorm2d]:
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def load_checkpoint(path, device="cpu") -> ResNet18:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = ResNet18(ck.get("num_classes", NUM_CLASSES))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()
