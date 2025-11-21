import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
num_timesteps = 1000
batch_size = 128
num_epochs = 10
learning_rate = 1e-3
beta_start = 1e-4
beta_end = 0.02
img_size = 28
channels = 1

# Linear beta schedule
betas = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

# Forward diffusion process
def forward_diffusion(x0, t, noise):
    sqrt_alpha_t = sqrt_alphas_cumprod[t][:, None, None, None]
    sqrt_one_minus_alpha_t = sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
    return sqrt_alpha_t * x0 + sqrt_one_minus_alpha_t * noise

# U-Net model
class UNet(nn.Module):
    def __init__(self, channels=1):
        super(UNet, self).__init__()
        self.time_dim = 128
        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        # Projection to match x3 channels
        self.time_embed_proj = nn.Linear(self.time_dim, 256)
        
        # Encoder
        self.conv1 = nn.Conv2d(channels, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, stride=2)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, stride=2)
        # Decoder
        self.upconv1 = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1)
        self.upconv2 = nn.ConvTranspose2d(128+128, 64, 4, stride=2, padding=1)
        self.out = nn.Conv2d(64+64, channels, 3, padding=1)  # Fixed: 64+64=128 channels
        self.act = nn.SiLU()

    def forward(self, x, t):
        t_embed = self.time_embed(t.unsqueeze(-1).float())
        t_embed = self.time_embed_proj(t_embed).view(-1, 256, 1, 1)
        
        # Encoder
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(x1))
        x3 = self.act(self.conv3(x2))
        
        # Add time embedding
        x3 = x3 + t_embed
        
        # Decoder
        x = self.act(self.upconv1(x3))
        x = torch.cat([x, x2], dim=1)  # x: 128 + x2: 128 = 256 channels
        x = self.act(self.upconv2(x))
        x = torch.cat([x, x1], dim=1)  # x: 64 + x1: 64 = 128 channels
        return self.out(x)

# Data loading
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model, optimizer, and loss
model = UNet(channels=channels).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.MSELoss()

# Training loop
def train():
    model.train()
    for epoch in range(num_epochs):
        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(device)
            batch_size = images.shape[0]
            
            # Sample timesteps and noise
            t = torch.randint(0, num_timesteps, (batch_size,), device=device)
            noise = torch.randn_like(images).to(device)
            x_t = forward_diffusion(images, t, noise)
            
            # Predict noise
            predicted_noise = model(x_t, t)
            loss = criterion(predicted_noise, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}')

# Sampling function
@torch.no_grad()
def sample(num_samples=16):
    model.eval()
    x = torch.randn(num_samples, channels, img_size, img_size).to(device)
    for t in reversed(range(num_timesteps)):
        t_tensor = torch.full((num_samples,), t, device=device)
        predicted_noise = model(x, t_tensor)
        alpha_t = alphas[t]
        alpha_cumprod_t = alphas_cumprod[t]
        beta_t = betas[t]
        
        x = (1 / torch.sqrt(alpha_t)) * (x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise)
        if t > 0:
            x += torch.sqrt(beta_t) * torch.randn_like(x)
    
    x = (x.clamp(-1, 1) + 1) / 2  # Denormalize
    x = x.cpu().numpy()
    
    # Plot samples
    plt.figure(figsize=(10, 10))
    for i in range(num_samples):
        plt.subplot(4, 4, i+1)
        plt.imshow(x[i, 0], cmap='gray')
        plt.axis('off')
    plt.savefig('generated_images.png')
    plt.close()

if __name__ == '__main__':
    train()
    sample()