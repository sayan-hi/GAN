import torch
import torch.nn as nn


# ============================================================
# CONFIG
# ============================================================

NZ = 100
NGF = 64
NDF = 64
NC = 1


# ============================================================
# WEIGHT INITIALIZATION
# ============================================================

def weights_init(m):

    classname = m.__class__.__name__

    if "Conv" in classname:

        nn.init.normal_(
            m.weight.data,
            0.0,
            0.02
        )

        if m.bias is not None:
            nn.init.constant_(
                m.bias.data,
                0
            )

    elif "BatchNorm" in classname:

        nn.init.normal_(
            m.weight.data,
            1.0,
            0.02
        )

        nn.init.constant_(
            m.bias.data,
            0
        )


# ============================================================
# GENERATOR
# ============================================================

class Generator(nn.Module):

    def __init__(self):

        super().__init__()

        self.main = nn.Sequential(

            # 100 x 1 x 1
            nn.ConvTranspose2d(
                NZ,
                NGF * 16,
                4,
                1,
                0,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 16),
            nn.ReLU(True),

            # 4 -> 8
            nn.ConvTranspose2d(
                NGF * 16,
                NGF * 8,
                4,
                2,
                1,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 8),
            nn.ReLU(True),

            # 8 -> 16
            nn.ConvTranspose2d(
                NGF * 8,
                NGF * 4,
                4,
                2,
                1,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 4),
            nn.ReLU(True),

            # 16 -> 32
            nn.ConvTranspose2d(
                NGF * 4,
                NGF * 2,
                4,
                2,
                1,
                bias=False
            ),
            nn.BatchNorm2d(NGF * 2),
            nn.ReLU(True),

            # 32 -> 64
            nn.ConvTranspose2d(
                NGF * 2,
                NGF,
                4,
                2,
                1,
                bias=False
            ),
            nn.BatchNorm2d(NGF),
            nn.ReLU(True),

            # 64 -> 128
            nn.ConvTranspose2d(
                NGF,
                NC,
                4,
                2,
                1,
                bias=False
            ),

            nn.Tanh()
        )

    def forward(self, x):

        return self.main(x)


# ============================================================
# CRITIC
# ============================================================

class Critic(nn.Module):

    def __init__(self):

        super().__init__()

        self.main = nn.Sequential(

            # 128 -> 64
            nn.Conv2d(
                NC,
                NDF,
                4,
                2,
                1,
                bias=False
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            # 64 -> 32
            nn.Conv2d(
                NDF,
                NDF * 2,
                4,
                2,
                1,
                bias=False
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            # 32 -> 16
            nn.Conv2d(
                NDF * 2,
                NDF * 4,
                4,
                2,
                1,
                bias=False
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            # 16 -> 8
            nn.Conv2d(
                NDF * 4,
                NDF * 8,
                4,
                2,
                1,
                bias=False
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            # 8 -> 4
            nn.Conv2d(
                NDF * 8,
                NDF * 16,
                4,
                2,
                1,
                bias=False
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            # 4 x 4 -> scalar
            nn.Conv2d(
                NDF * 16,
                1,
                4,
                1,
                0,
                bias=False
            )
        )

    def forward(self, x):

        return self.main(x).view(
            x.size(0),
            -1
        )