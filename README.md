# Underwater Image Enhancement using CycleGAN + Perceptual Loss

## Overview

Underwater images often suffer from **color distortion, haze, and low contrast** due to light absorption and scattering in water.
This project uses **CycleGAN (unpaired image-to-image translation)** enhanced with **Perceptual Loss (VGG19)** to restore natural colors and improve visual clarity.

---

## Objectives

* Enhance underwater images without paired datasets
* Restore realistic colors and textures
* Reduce haze and improve contrast
* Build an interactive demo for real-time usage

---

## Methodology

### CycleGAN

* Learns mapping between:

  * Domain A: Underwater images
  * Domain B: Clear images
* Uses:

  * Adversarial Loss
  * Cycle Consistency Loss
  * Identity Loss

### Perceptual Loss

* Uses VGG19 to extract high-level features
* Compares generated and target images in **feature space instead of pixel space**
* Improves:

  * Texture sharpness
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
├── inference.py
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

Install dependencies:

```bash
pip install torch torchvision torchaudio
pip install gradio pillow tqdm numpy scikit-image
```

---

## Dataset Setup

Organize dataset as:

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

Run training:

```bash
python train.py
```

### Training Details:

* Image size: 256×256
* Batch size: 1 (important for GAN stability)
* Epochs: 100–200 recommended

### Outputs:

* Model checkpoints → `checkpoints/`
* Sample results → `samples/`

---

## Inference

Test on a single image:

```bash
python inference.py --input input.jpg --output output.jpg
```

---

## Web Demo (Gradio)

Launch interactive app:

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
* Clean UI using Gradio

---

## Results

### Improvements:

* Enhanced color balance
* Reduced haze
* Better contrast
* Sharper textures

### Evaluation Metrics:

* PSNR (Peak Signal-to-Noise Ratio)
* SSIM (Structural Similarity Index)

---

## Limitations

* May over-saturate colors in some cases
* Requires sufficient training data
* GAN training can be unstable

---

## Key Highlights

* Uses **unpaired learning (CycleGAN)**
* Enhanced with **Perceptual Loss (VGG-based)**
* Full pipeline: training → inference → deployment
* Interactive demo included

---

## Tech Stack

* PyTorch
* CycleGAN
* VGG19 (Perceptual Loss)
* Gradio

---

## Future Improvements

* Add attention mechanism
* Use Wasserstein GAN for stability
* Improve dataset diversity
* Deploy on cloud (Hugging Face / Streamlit Cloud)

---

## Author

[Chethana T V]

---

## Conclusion

This project demonstrates how **GANs combined with perceptual learning** can effectively solve real-world image degradation problems, especially in challenging environments like underwater imaging.

