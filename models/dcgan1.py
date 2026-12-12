import torch
import torch.nn as nn


# ============================================================
# DCGAN-1 CONFIGURATION
# ============================================================

NZ = 100          # Noise vector size
NGF = 64          # Generator feature maps
NDF = 64          # Discriminator feature maps
NC = 1            # Grayscale MRI
IMAGE_SIZE = 128


# ============================================================
# WEIGHT INITIALIZATION
# ============================================================

def weights_init(m):

    classname = m.__class__.__name__

    if classname.find("Conv") != -1:

        nn.init.normal_(
            m.weight.data,
            0.0,
            0.02
        )

    elif classname.find("BatchNorm") != -1:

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

    def __init__(
        self,
        nz=NZ,
        ngf=NGF,
        nc=NC
    ):

        super().__init__()

        self.main = nn.Sequential(

            # ------------------------------------------
            # z → 4×4
            # ------------------------------------------

            nn.ConvTranspose2d(
                nz,
                ngf * 16,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False
            ),

            nn.BatchNorm2d(
                ngf * 16
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),


            # ------------------------------------------
            # 4×4 → 8×8
            # ------------------------------------------

            nn.ConvTranspose2d(
                ngf * 16,
                ngf * 8,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ngf * 8
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),


            # ------------------------------------------
            # 8×8 → 16×16
            # ------------------------------------------

            nn.ConvTranspose2d(
                ngf * 8,
                ngf * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ngf * 4
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),


            # ------------------------------------------
            # 16×16 → 32×32
            # ------------------------------------------

            nn.ConvTranspose2d(
                ngf * 4,
                ngf * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ngf * 2
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),


            # ------------------------------------------
            # 32×32 → 64×64
            # ------------------------------------------

            nn.ConvTranspose2d(
                ngf * 2,
                ngf,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ngf
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),


            # ------------------------------------------
            # 64×64 → 128×128
            # ------------------------------------------

            nn.ConvTranspose2d(
                ngf,
                nc,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            # MRI intensity → [-1, 1]
            nn.Tanh()
        )


    def forward(self, z):

        return self.main(z)


# ============================================================
# DISCRIMINATOR
# ============================================================

class Discriminator(nn.Module):

    def __init__(
        self,
        nc=NC,
        ndf=NDF
    ):

        super().__init__()

        self.main = nn.Sequential(

            # ------------------------------------------
            # 128×128 → 64×64
            # ------------------------------------------

            nn.Conv2d(
                nc,
                ndf,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            nn.Dropout(
                0.25
            ),


            # ------------------------------------------
            # 64×64 → 32×32
            # ------------------------------------------

            nn.Conv2d(
                ndf,
                ndf * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ndf * 2
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            nn.Dropout(
                0.25
            ),


            # ------------------------------------------
            # 32×32 → 16×16
            # ------------------------------------------

            nn.Conv2d(
                ndf * 2,
                ndf * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ndf * 4
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            nn.Dropout(
                0.25
            ),


            # ------------------------------------------
            # 16×16 → 8×8
            # ------------------------------------------

            nn.Conv2d(
                ndf * 4,
                ndf * 8,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ndf * 8
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            nn.Dropout(
                0.25
            ),


            # ------------------------------------------
            # 8×8 → 4×4
            # ------------------------------------------

            nn.Conv2d(
                ndf * 8,
                ndf * 16,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                ndf * 16
            ),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            nn.Dropout(
                0.25
            )
        )

        # Final classification layer
        self.output = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                ndf * 16 * 4 * 4,
                1
            ),

            nn.Sigmoid()
        )


    def forward(self, x):

        features = self.main(x)

        return self.output(features)