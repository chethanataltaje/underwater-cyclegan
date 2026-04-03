import torch
import torch.nn as nn

# -----------------------------
# Weight Initialization
# -----------------------------
def weights_init_normal(m):
    """Initialize Conv and InstanceNorm layers"""
    classname = m.__class__.__name__

    if classname.find('Conv') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find('InstanceNorm2d') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


# -----------------------------
# Residual Block
# -----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super().__init__()

        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3, bias=False),
            nn.InstanceNorm2d(in_features, affine=True),  # improved
            nn.ReLU(inplace=True),

            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3, bias=False),
            nn.InstanceNorm2d(in_features, affine=True)
        )

    def forward(self, x):
        return x + self.block(x)


# -----------------------------
# Generator (ResNet-based)
# -----------------------------
class Generator(nn.Module):
    """
    CycleGAN Generator:
    Underwater → Clear OR Clear → Underwater
    """

    def __init__(self, input_nc=3, output_nc=3, num_residual_blocks=9):
        super().__init__()

        # Initial layer
        self.initial = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, kernel_size=7, bias=False),
            nn.InstanceNorm2d(64, affine=True),
            nn.ReLU(inplace=True)
        )

        # Downsampling
        self.down = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(256, affine=True),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(256) for _ in range(num_residual_blocks)]
        )

        # Upsampling
        self.up = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=True),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(64, affine=True),
            nn.ReLU(inplace=True)
        )

        # Output layer
        self.output = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, kernel_size=7, bias=False),
            nn.Tanh()  # Output range [-1, 1]
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.down(x)
        x = self.res_blocks(x)
        x = self.up(x)
        return self.output(x)


# -----------------------------
# Discriminator (PatchGAN)
# -----------------------------
class Discriminator(nn.Module):
    """
    PatchGAN Discriminator:
    Classifies image patches as real/fake
    """

    def __init__(self, input_nc=3):
        super().__init__()

        def block(in_filters, out_filters, normalize=True):
            layers = [
                nn.Conv2d(in_filters, out_filters, kernel_size=4, stride=2, padding=1)
            ]

            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters, affine=True))

            layers.append(nn.LeakyReLU(0.2, inplace=True))

            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            block(input_nc, 64, normalize=False),
            block(64, 128),
            block(128, 256),
            block(256, 512),

            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, kernel_size=4, padding=1)  # Patch output
        )

    def forward(self, x):
        return self.model(x)