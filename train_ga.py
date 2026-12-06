import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, utils

# Configuration
LATENT_DIM = 100
BATCH_SIZE = 128
EPOCHS = 30
LR = 0.0002
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("outputs", exist_ok=True)


# ~1.01M Parameter Generator (100 -> 3x32x32)
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4 * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv_blocks = nn.Sequential(
            nn.Upsample(scale_factor=2),  # 4x4 -> 8x8
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2),  # 8x8 -> 16x16
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2),  # 16x16 -> 32x32
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 3, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        x = self.fc(z).view(-1, 256, 4, 4)
        return self.conv_blocks(x)


# Discriminator (Judges real vs. fake 32x32 images)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),  # 32x32 -> 16x16
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),  # 16x16 -> 8x8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),  # 8x8 -> 4x4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, img):
        return self.net(img)


def main():
    gen = Generator(LATENT_DIM).to(DEVICE)
    disc = Discriminator().to(DEVICE)
    param_count = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    print(f"Device: {DEVICE} | Generator parameters: {param_count:,}")

    # Auto-downloads CIFAR-10 (50,000 32x32 color images)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    criterion = nn.BCELoss()
    opt_g = optim.Adam(gen.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=LR, betas=(0.5, 0.999))
    fixed_noise = torch.randn(64, LATENT_DIM, device=DEVICE)

    for epoch in range(1, EPOCHS + 1):
        for real_imgs, _ in loader:
            real_imgs = real_imgs.to(DEVICE)
            b_size = real_imgs.size(0)
            real_labels = torch.ones(b_size, 1, device=DEVICE)
            fake_labels = torch.zeros(b_size, 1, device=DEVICE)

            # Train Discriminator
            opt_d.zero_grad()
            loss_real = criterion(disc(real_imgs), real_labels)
            noise = torch.randn(b_size, LATENT_DIM, device=DEVICE)
            fake_imgs = gen(noise)
            loss_fake = criterion(disc(fake_imgs.detach()), fake_labels)
            loss_d = loss_real + loss_fake
            loss_d.backward()
            opt_d.step()

            # Train Generator
            opt_g.zero_grad()
            loss_g = criterion(disc(fake_imgs), real_labels)
            loss_g.backward()
            opt_g.step()

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Loss D: {loss_d.item():.4f} | Loss G: {loss_g.item():.4f}")
        with torch.no_grad():
            samples = gen(fixed_noise)
            utils.save_image(samples, f"outputs/epoch_{epoch:02d}.png", normalize=True, nrow=8)

    torch.save(gen.state_dict(), "generator_1m.pth")
    print("Training complete! Saved weights to generator_1m.pth")


if __name__ == "__main__":
    main()
