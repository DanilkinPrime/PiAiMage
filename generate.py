import os
import torch
from torchvision import utils
from train_gan import Generator, LATENT_DIM

MODEL_PATH = "generator_1m.pth"
OUTPUT_DIR = "generated"
NUM_IMAGES = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model on CPU
device = torch.device("cpu")
gen = Generator(LATENT_DIM).to(device)
gen.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
gen.eval()

with torch.no_grad():
    noise = torch.randn(NUM_IMAGES, LATENT_DIM, device=device)
    fake_images = gen(noise)

    for i in range(NUM_IMAGES):
        out_path = os.path.join(OUTPUT_DIR, f"image_{i+1:02d}.png")
        utils.save_image(fake_images[i], out_path, normalize=True)

print(f"Generated {NUM_IMAGES} 32x32 images in '{OUTPUT_DIR}/'")
