import torch
import torch.nn as nn
import torchvision.models as models


class VGGPerceptualLoss(nn.Module):
    """
    VGG19-based Perceptual Loss
    Improves texture, color, and realism
    """

    def __init__(self, device):
        super().__init__()

        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.vgg = vgg.eval().to(device)

        # Freeze VGG
        for param in self.vgg.parameters():
            param.requires_grad = False

        # Selected feature layers
        self.layers = [3, 8, 17, 26, 35]

        # ImageNet normalization
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    def normalize(self, x):
        """[-1,1] → [0,1] → ImageNet normalization"""
        x = (x + 1) / 2.0
        return (x - self.mean) / self.std

    def forward(self, input, target):
        # Ensure same device
        target = target.to(input.device)

        input = self.normalize(input)
        target = self.normalize(target)

        loss = 0.0
        x = input
        y = target

        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)

            if i in self.layers:
                loss += nn.functional.l1_loss(x, y)

        return loss