import torch
from torchvision.models import resnet18

from vtts import data, models_torch


def test_resnet18_matches_torchvision_on_the_same_weights():
    torch.manual_seed(0)
    ref = resnet18(num_classes=10).eval()
    for m in ref.modules():  # non-trivial BN statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)
            m.weight.data.uniform_(0.5, 1.5)
    ours = models_torch.ResNet18(10).eval()
    ours.load_state_dict(ref.state_dict())
    x = torch.rand(2, 3, data.IMAGE_SIZE, data.IMAGE_SIZE)
    mean = torch.tensor(data.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.STD).view(1, 3, 1, 1)
    torch.testing.assert_close(ours(x), ref((x - mean) / std), rtol=1e-4, atol=1e-4)


def test_parameter_count():
    n = sum(p.numel() for p in models_torch.ResNet18(10).parameters())
    assert n == 11_181_642
