# Underwater Image Enhancement using CycleGAN + Perceptual Loss

## Overview

Underwater images often suffer from **color distortion, haze, and low contrast** due to light absorption and scattering.
This project leverages **CycleGAN (unpaired image-to-image translation)** enhanced with **Perceptual Loss (VGG19)** to restore natural colors and improve visual clarity.

---

## Objectives

* Enhance underwater images without requiring paired datasets
* Restore realistic colors and textures
* Reduce haze and improve contrast
* Provide an interactive demo for real-time usage

---

## Methodology

### CycleGAN

* Learns mapping between two domains:

  * **Domain A:** Underwater images
  * **Domain B:** Clear images
* Uses:

  * Adversarial Loss
  * Cycle Consistency Loss
  * Identity Loss

---

### Perceptual Loss (VGG19)

* Extracts high-level visual features using VGG19
* Compares images in **feature space instead of pixel space**
* Improves:

  * Texture quality
  * Color realism
  * Structural consistency

---

## Project Structure

```
underwater_cyclegan/
│
├── config.py
├── models.py
├── dataset.py
├── utils.py
├── perceptual_loss.py
├── train.py
├── app.py
│
├── dataset/
│   ├── trainA/     # underwater images
│   ├── trainB/     # clear images
│
├── checkpoints/
├── samples/
└── README.md
```

---

## Installation

```bash
pip install torch torchvision torchaudio
pip install gradio pillow tqdm numpy scikit-image
```

---

## Dataset Setup

Organize your dataset as:

```
dataset/
├── trainA/   # distorted underwater images
├── trainB/   # clear images
```

### Suggested Datasets:

* EUVP (Underwater Enhancement Dataset)
* UIEB (Real-world underwater dataset)

---

## Training

```bash
python train.py
```

### Training Configuration:

* Image size: **128 × 128**
* Batch size: **1** (important for GAN stability)
* Epochs: **~20–30 (optimal for this setup)**

### Outputs:

* Model checkpoints → `checkpoints/`
* Sample outputs → `samples/`

---

## Inference

Run the trained model on an image using the Gradio app or custom scripts.

---

## Web Demo (Gradio)

Launch the interactive demo:

```bash
python app.py
```

Open in browser:

```
http://127.0.0.1:7860
```

### Features:

* Upload underwater image
* Real-time enhancement
* Side-by-side comparison
* Clean UI

---

## Results

### Improvements:

* Enhanced color balance
* Reduced haze
* Improved contrast
* Better visual clarity

### Metrics Used:

* PSNR (Peak Signal-to-Noise Ratio)
* SSIM (Structural Similarity Index)

---

## Limitations

* Performance depends on dataset domain
* Struggles with **out-of-distribution images** (e.g., aquarium or indoor scenes)
* GAN training may introduce noise/artifacts
* Fine details may be slightly blurred

---

## Key Highlights

* Unpaired image translation using **CycleGAN**
* Enhanced with **VGG-based Perceptual Loss**
* End-to-end pipeline:

  * Training → Evaluation → Deployment
* Interactive demo included

---

## Tech Stack

* PyTorch
* CycleGAN
* VGG19 (Perceptual Loss)
* Gradio

---

## Future Improvements

* Incorporate attention mechanisms
* Use Wasserstein GAN for improved stability
* Train on larger and more diverse datasets
* Deploy on cloud platforms (Hugging Face / Streamlit Cloud)

---

## Author

**Chethana T V**

