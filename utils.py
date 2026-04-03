import torch
import torchvision.utils as vutils
import random
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import os


# -----------------------------
# Replay Buffer
# -----------------------------
class ReplayBuffer:
    """Replay buffer for discriminator stability"""

    def __init__(self, max_size=50):
        assert max_size > 0, "Buffer size must be positive"
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, data):
        to_return = []
        for element in data:
            element = element.unsqueeze(0)

            if len(self.data) < self.max_size:
                self.data.append(element)
                to_return.append(element)
            else:
                if random.random() > 0.5:
                    i = random.randint(0, self.max_size - 1)
                    to_return.append(self.data[i].clone())
                    self.data[i] = element
                else:
                    to_return.append(element)

        return torch.cat(to_return)


# -----------------------------
# Denormalization
# -----------------------------
def denormalize(tensor):
    """Convert [-1,1] → [0,1]"""
    return (tensor + 1) / 2.0


# -----------------------------
# Save Images
# -----------------------------
def save_image_grid(images, path, nrow=4):
    """Save batch of images as grid"""
    images = denormalize(images).clamp(0, 1)
    vutils.save_image(images, path, nrow=nrow)


# -----------------------------
# PSNR
# -----------------------------
def calculate_psnr(real, fake):
    """PSNR (higher is better)"""
    real = denormalize(real).clamp(0, 1).cpu().numpy()
    fake = denormalize(fake).clamp(0, 1).cpu().numpy()

    real = np.transpose(real, (0, 2, 3, 1))  # BCHW → BHWC
    fake = np.transpose(fake, (0, 2, 3, 1))

    psnrs = [
        peak_signal_noise_ratio(r, f, data_range=1.0)
        for r, f in zip(real, fake)
    ]

    return float(np.mean(psnrs))


# -----------------------------
# SSIM
# -----------------------------
def calculate_ssim(real, fake):
    """SSIM (closer to 1 is better)"""
    real = denormalize(real).clamp(0, 1).cpu().numpy()
    fake = denormalize(fake).clamp(0, 1).cpu().numpy()

    real = np.transpose(real, (0, 2, 3, 1))
    fake = np.transpose(fake, (0, 2, 3, 1))

    ssims = []
    for r, f in zip(real, fake):
        ssim = structural_similarity(
            r, f,
            channel_axis=-1,   # NEW correct argument
            data_range=1.0
        )
        ssims.append(ssim)

    return float(np.mean(ssims))


# -----------------------------
# Load Checkpoint
# -----------------------------
def load_checkpoint(model, optimizer, path):
    """Load model checkpoint if exists"""
    if os.path.exists(path):
        checkpoint = torch.load(path, map_location='cpu')

        model.load_state_dict(checkpoint['model'])

        if optimizer is not None and 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])

        epoch = checkpoint.get('epoch', 0)

        print(f"✅ Loaded checkpoint from {path} (epoch {epoch})")
        return epoch

    return 0