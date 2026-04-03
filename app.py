import gradio as gr
import torch
from PIL import Image
import torchvision.transforms as transforms
from models import Generator
from config import Config
from utils import denormalize
import os

config = Config()
device = config.DEVICE

# ---------------- Load Model ----------------
G = Generator().to(device)

checkpoint_path = config.CHECKPOINT_DIR / "G_epoch_20.pth"

if checkpoint_path.exists():
    ckpt = torch.load(checkpoint_path, map_location=device)
    G.load_state_dict(ckpt["model"])
    print("✅ Loaded trained model")
else:
    raise FileNotFoundError("❌ No trained model found. Run train.py first.")

G.eval()

# ---------------- Transform ----------------
transform = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# ---------------- Inference ----------------
def enhance_underwater(image):
    try:
        if image is None:
            return None, None

        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            enhanced = G(input_tensor)

        enhanced_img = denormalize(enhanced.squeeze(0)).clamp(0, 1)
        enhanced_pil = transforms.ToPILImage()(enhanced_img.cpu())

        # Side-by-side comparison
        comparison = Image.new('RGB', (image.width * 2, image.height))
        comparison.paste(image, (0, 0))
        comparison.paste(enhanced_pil.resize(image.size), (image.width, 0))

        return enhanced_pil, comparison

    except Exception as e:
        print("Error:", e)
        return None, None


# ---------------- UI ----------------
with gr.Blocks(title="🌊 Underwater Image Enhancer") as demo:

    gr.Markdown("# 🌊 Underwater Image Enhancement")
    gr.Markdown("Upload an underwater image → get enhanced output using CycleGAN + Perceptual Loss")

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Upload Image", height=400)
            enhance_btn = gr.Button("✨ Enhance Image")

        with gr.Column():
            output_img = gr.Image(type="pil", label="Enhanced Image", height=400)

    gr.Markdown("### Comparison")
    comparison_img = gr.Image(type="pil", label="Original vs Enhanced")

    # Optional examples (safe)
    if os.path.exists("examples"):
        gr.Examples(
            examples=[
                "examples/underwater1.jpg",
                "examples/underwater2.jpg"
            ],
            inputs=input_img,
            outputs=[output_img, comparison_img],
            fn=enhance_underwater,
            cache_examples=False
        )

    enhance_btn.click(
        fn=enhance_underwater,
        inputs=input_img,
        outputs=[output_img, comparison_img]
    )

demo.launch(share=True)