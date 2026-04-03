import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from config import Config
from models import Generator, Discriminator, weights_init_normal
from dataset import get_dataloader
from utils import ReplayBuffer, save_image_grid
from perceptual_loss import VGGPerceptualLoss

# ---------------- Setup ----------------
print("STEP 1: Starting script")
config = Config()
device = config.DEVICE
print("STEP 2: Device:", device)

print("STEP 3: Creating models")
print(f"🚀 Training on {device}")

# Models
G = Generator().to(device)   # A → B
F = Generator().to(device)   # B → A
D_A = Discriminator().to(device)
D_B = Discriminator().to(device)

G.apply(weights_init_normal)
F.apply(weights_init_normal)
D_A.apply(weights_init_normal)
D_B.apply(weights_init_normal)

# Optimizers
optimizer_G = Adam(list(G.parameters()) + list(F.parameters()), lr=config.LR, betas=config.BETAS)
optimizer_D_A = Adam(D_A.parameters(), lr=config.LR, betas=config.BETAS)
optimizer_D_B = Adam(D_B.parameters(), lr=config.LR, betas=config.BETAS)

# LR decay
def lr_lambda(epoch):
    return 1.0 - max(0, epoch - config.DECAY_EPOCH) / (config.NUM_EPOCHS - config.DECAY_EPOCH)

scheduler_G = LambdaLR(optimizer_G, lr_lambda=lr_lambda)
scheduler_D_A = LambdaLR(optimizer_D_A, lr_lambda=lr_lambda)
scheduler_D_B = LambdaLR(optimizer_D_B, lr_lambda=lr_lambda)

# Buffers
fake_A_buffer = ReplayBuffer()
fake_B_buffer = ReplayBuffer()

# Losses
criterion_GAN = nn.MSELoss()
criterion_cycle = nn.L1Loss()
criterion_identity = nn.L1Loss()
perceptual_loss_fn = VGGPerceptualLoss(device)
print("STEP 4: Creating dataloader")
# Data
train_loader = get_dataloader(
    str(config.DATASET_ROOT / "trainA"),
    str(config.DATASET_ROOT / "trainB"),
    config.IMAGE_SIZE,
    config.BATCH_SIZE,
    config.NUM_WORKERS
)

print("🔥 Training CycleGAN + Perceptual Loss...")

# ---------------- Training ----------------
for epoch in range(config.NUM_EPOCHS):
    G.train(); F.train(); D_A.train(); D_B.train()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")

    for i, batch in enumerate(pbar):
        real_A = batch["A"].to(device)
        real_B = batch["B"].to(device)

        # ---------------- Generators ----------------
        optimizer_G.zero_grad()

        fake_B = G(real_A)
        fake_A = F(real_B)

        # Identity
        loss_id = (
            criterion_identity(G(real_A), real_A) +
            criterion_identity(F(real_B), real_B)
        ) / 2 * config.LAMBDA_IDENTITY

        # GAN
        loss_gan = (
            criterion_GAN(D_B(fake_B), torch.ones_like(D_B(fake_B))) +
            criterion_GAN(D_A(fake_A), torch.ones_like(D_A(fake_A)))
        ) / 2

        # Cycle
        recovered_A = F(fake_B)
        recovered_B = G(fake_A)
        loss_cycle = (
            criterion_cycle(recovered_A, real_A) +
            criterion_cycle(recovered_B, real_B)
        ) / 2 * config.LAMBDA_CYCLE

        # ⭐ Perceptual
        loss_perc = perceptual_loss_fn(fake_B, real_B) * config.LAMBDA_PERCEPTUAL

        # Total
        loss_G = loss_gan + loss_cycle + loss_id + loss_perc
        loss_G.backward()
        optimizer_G.step()

        # ---------------- Discriminator A ----------------
        optimizer_D_A.zero_grad()

        fake_A_ = fake_A_buffer.push_and_pop(fake_A.detach())

        loss_D_A = (
            criterion_GAN(D_A(real_A), torch.ones_like(D_A(real_A))) +
            criterion_GAN(D_A(fake_A_), torch.zeros_like(D_A(fake_A_)))
        ) / 2

        loss_D_A.backward()
        optimizer_D_A.step()

        # ---------------- Discriminator B ----------------
        optimizer_D_B.zero_grad()

        fake_B_ = fake_B_buffer.push_and_pop(fake_B.detach())

        loss_D_B = (
            criterion_GAN(D_B(real_B), torch.ones_like(D_B(real_B))) +
            criterion_GAN(D_B(fake_B_), torch.zeros_like(D_B(fake_B_)))
        ) / 2

        loss_D_B.backward()
        optimizer_D_B.step()

        # ---------------- Logging ----------------
        if i % config.LOG_INTERVAL == 0:
            pbar.set_postfix({
                "G": f"{loss_G.item():.3f}",
                "Perc": f"{loss_perc.item():.3f}"
            })

        # Save sample
        if i % 200 == 0:
            save_image_grid(
                torch.cat([real_A, fake_B], dim=0),
                config.SAMPLE_DIR / f"epoch_{epoch}_iter_{i}.png",
                nrow=2
            )

    # LR decay
    scheduler_G.step()
    scheduler_D_A.step()
    scheduler_D_B.step()

    # Save checkpoint
    if (epoch + 1) % config.SAVE_EPOCH_INTERVAL == 0:
        torch.save(
        {"model": G.state_dict()},
        config.CHECKPOINT_DIR / f"G_epoch_{epoch+1}.pth"
    )
print("✅ Training completed!")