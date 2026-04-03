import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from glob import glob
import random


class UnderwaterDataset(Dataset):
    """Unpaired dataset loader for CycleGAN"""

    def __init__(self, root_A, root_B, transform=None):
        self.root_A = root_A
        self.root_B = root_B
        self.transform = transform

        self.files_A = sorted(glob(os.path.join(root_A, '*.*')))
        self.files_B = sorted(glob(os.path.join(root_B, '*.*')))

        if len(self.files_A) == 0 or len(self.files_B) == 0:
            raise ValueError(f"No images found in {root_A} or {root_B}")

        print(f"✅ Loaded {len(self.files_A)} underwater (A) + {len(self.files_B)} clear (B) images")

    def __getitem__(self, index):
        # Get image from domain A
        img_A = Image.open(self.files_A[index % len(self.files_A)]).convert('RGB')

        # Random image from domain B (IMPORTANT for unpaired training)
        img_B = Image.open(random.choice(self.files_B)).convert('RGB')

        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)

        return {'A': img_A, 'B': img_B}

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))


def get_dataloader(root_A, root_B, image_size=256, batch_size=1, num_workers=2, is_train=True):

    if is_train:
        transform = transforms.Compose([
            transforms.Resize((286, 286)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5))  # [-1, 1]
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5))
        ])

    dataset = UnderwaterDataset(root_A, root_B, transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )