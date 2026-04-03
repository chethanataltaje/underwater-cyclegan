from pathlib import Path
import torch

class Config:
    # ------------------ Basic ------------------
    IMAGE_SIZE = 128
    BATCH_SIZE = 1              # Important for CycleGAN
    NUM_WORKERS = 0           # Reduce if system is slow

    # ------------------ Training ------------------
    NUM_EPOCHS = 50           # Start with 50–100 (increase later)
    LR = 0.0002
    BETAS = (0.5, 0.999)

    # ------------------ Loss Weights ------------------
    LAMBDA_CYCLE = 10.0
    LAMBDA_IDENTITY = 1.0
    LAMBDA_PERCEPTUAL = 0.3    # Your improvement

    # ------------------ LR Decay ------------------
    DECAY_EPOCH = 25           # Start decay halfway

    # ------------------ Device ------------------
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------ Paths ------------------
    DATASET_ROOT = Path("dataset")
    CHECKPOINT_DIR = Path("checkpoints")
    SAMPLE_DIR = Path("samples")

    # ------------------ Logging ------------------
    LOG_INTERVAL = 50
    SAVE_EPOCH_INTERVAL = 1


# Create folders automatically
Config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
Config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)