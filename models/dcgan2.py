import torch
import torch.nn as nn


# ============================================================
# DCGAN-2
# 128x128 Grayscale Brain MRI
# ============================================================

NZ = 100       # latent vector size
NGF = 64       # generator feature maps
NDF = 64       # discriminator feature maps
NC = 1         # grayscale


# ------------------------------------------------------------
# Weight initialization
# ------------------------------------------------------------

def weights_init(m):
    classname = m.__class__.__name__

    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ------------------------------------------------------------
# Generator
# ------------------------------------------------------------

class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(

            # z: [B, 100, 1, 1]
            # -> [B, 1024, 4, 4]
            nn.ConvTranspose2d(
                NZ,
                NGF * 16,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 16),
            nn.ReLU(True),

            # 4 -> 8
            nn.ConvTranspose2d(
                NGF * 16,
                NGF * 8,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 8),
            nn.ReLU(True),

            # 8 -> 16
            nn.ConvTranspose2d(
                NGF * 8,
                NGF * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 4),
            nn.ReLU(True),

            # 16 -> 32
            nn.ConvTranspose2d(
                NGF * 4,
                NGF * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 2),
            nn.ReLU(True),

            # 32 -> 64
            nn.ConvTranspose2d(
                NGF * 2,
                NGF,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NGF),
            nn.ReLU(True),

            # 64 -> 128
            nn.ConvTranspose2d(
                NGF,
                NC,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            # output range [-1, 1]
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)


# ------------------------------------------------------------
# Discriminator
# ------------------------------------------------------------

class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(

            # 128 -> 64
            nn.Conv2d(
                NC,
                NDF,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 64 -> 32
            nn.Conv2d(
                NDF,
                NDF * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NDF * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 32 -> 16
            nn.Conv2d(
                NDF * 2,
                NDF * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NDF * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # 16 -> 8
            nn.Conv2d(
                NDF * 4,
                NDF * 8,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NDF * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # 8 -> 4
            nn.Conv2d(
                NDF * 8,
                NDF * 16,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(NDF * 16),
            nn.LeakyReLU(0.2, inplace=True),

            # 4x4 -> 1
            nn.Flatten(),
            nn.Linear(NDF * 16 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x)