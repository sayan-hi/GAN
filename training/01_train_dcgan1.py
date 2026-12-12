# import os
# import sys
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from torchvision.utils import make_grid, save_image


# # ============================================================
# # PROJECT ROOT
# # ============================================================

# PROJECT_ROOT = os.path.dirname(
#     os.path.dirname(os.path.abspath(__file__))
# )

# sys.path.insert(0, PROJECT_ROOT)


# # ============================================================
# # IMPORTS
# # ============================================================

# from data.datasets import BrainMRIDataset
# from models.dcgan1 import (
#     Generator,
#     Discriminator,
#     NZ,
#     weights_init
# )


# # ============================================================
# # CONFIGURATION
# # ============================================================

# CLASS_NAME = "glioma"
# CLASS_LABEL = 2

# BATCH_SIZE = 16

# EPOCHS = 15
# MAX_BATCHES = None

# LR = 0.0002
# BETA1 = 0.5

# RESUME_PATH = None
# DEVICE = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )


# # ============================================================
# # PATHS
# # ============================================================

# CSV_PATH = os.path.join(
#     PROJECT_ROOT,
#     "data",
#     "splits",
#     "train.csv"
# )

# IMAGE_DIR = os.path.join(
#     PROJECT_ROOT,
#     "data",
#     "processed",
#     "images",
#     "train"
# )

# OUTPUT_DIR = os.path.join(
#     PROJECT_ROOT,
#     "outputs",
#     "dcgan1",
#     CLASS_NAME
# )

# CHECKPOINT_DIR = os.path.join(
#     PROJECT_ROOT,
#     "checkpoints",
#     "dcgan1",
#     CLASS_NAME
# )

# os.makedirs(OUTPUT_DIR, exist_ok=True)
# os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# # ============================================================
# # DATASET
# # ============================================================

# dataset = BrainMRIDataset(
#     CSV_PATH,
#     IMAGE_DIR,
#     class_label=CLASS_LABEL
# )

# loader = DataLoader(
#     dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=True,
#     num_workers=0
# )


# # ============================================================
# # MODELS
# # ============================================================

# netG = Generator().to(DEVICE)
# netD = Discriminator().to(DEVICE)

# netG.apply(weights_init)
# netD.apply(weights_init)


# # ============================================================
# # LOSS
# # ============================================================

# criterion = nn.BCELoss()


# # ============================================================
# # OPTIMIZERS
# # ============================================================

# optimizerD = optim.Adam(
#     netD.parameters(),
#     lr=LR,
#     betas=(BETA1, 0.999)
# )

# optimizerG = optim.Adam(
#     netG.parameters(),
#     lr=LR,
#     betas=(BETA1, 0.999)
# )


# # ============================================================
# # FIXED NOISE
# # ============================================================

# fixed_noise = torch.randn(
#     4,
#     NZ,
#     1,
#     1,
#     device=DEVICE
# )


# # ============================================================
# # TRAINING
# # ============================================================

# print()
# print("=" * 60)
# print("DCGAN-1 CLASS-SPECIFIC TRAINING")
# print("=" * 60)

# print("Class        :", CLASS_NAME)
# print("Class label  :", CLASS_LABEL)
# print("Device       :", DEVICE)
# print("Dataset size :", len(dataset))
# print("Batch size   :", BATCH_SIZE)
# print("Epochs       :", EPOCHS)
# print("Max batches  :", MAX_BATCHES)
# print("Learning rate:", LR)
# print("=" * 60)


# for epoch in range(EPOCHS):

#     netG.train()
#     netD.train()

#     running_D_loss = 0.0
#     running_G_loss = 0.0

#     batches_processed = 0

#     print()
#     print(f"Epoch {epoch + 1}/{EPOCHS}")

#     for batch_idx, batch in enumerate(loader):

#         if batch_idx >= MAX_BATCHES:
#             break

#         real_images = batch["image"].to(DEVICE)

#         current_batch_size = real_images.size(0)

#         # ----------------------------------------------------
#         # Train Discriminator
#         # ----------------------------------------------------

#         netD.zero_grad()

#         real_labels = torch.ones(
#             current_batch_size,
#             1,
#             device=DEVICE
#         )

#         fake_labels = torch.zeros(
#             current_batch_size,
#             1,
#             device=DEVICE
#         )

#         # Real images
#         output_real = netD(real_images)

#         lossD_real = criterion(
#             output_real,
#             real_labels
#         )

#         lossD_real.backward()

#         # Fake images
#         noise = torch.randn(
#             current_batch_size,
#             NZ,
#             1,
#             1,
#             device=DEVICE
#         )

#         fake_images = netG(noise)

#         output_fake = netD(
#             fake_images.detach()
#         )

#         lossD_fake = criterion(
#             output_fake,
#             fake_labels
#         )

#         lossD_fake.backward()

#         lossD = lossD_real + lossD_fake

#         optimizerD.step()

#         # ----------------------------------------------------
#         # Train Generator
#         # ----------------------------------------------------

#         netG.zero_grad()

#         output_fake_for_G = netD(
#             fake_images
#         )

#         lossG = criterion(
#             output_fake_for_G,
#             real_labels
#         )

#         lossG.backward()

#         optimizerG.step()

#         # ----------------------------------------------------
#         # Statistics
#         # ----------------------------------------------------

#         running_D_loss += lossD.item()
#         running_G_loss += lossG.item()

#         batches_processed += 1

#         print(
#             f"Batch {batch_idx + 1:02d} "
#             f"D {lossD.item():.4f} "
#             f"G {lossG.item():.4f}"
#         )

#     # ========================================================
#     # EPOCH STATISTICS
#     # ========================================================

#     avg_D_loss = (
#         running_D_loss / batches_processed
#     )

#     avg_G_loss = (
#         running_G_loss / batches_processed
#     )

#     print()
#     print("Average D loss:", round(avg_D_loss, 4))
#     print("Average G loss:", round(avg_G_loss, 4))

#     # ========================================================
#     # GENERATE SAMPLE IMAGES
#     # ========================================================

#     netG.eval()

#     with torch.no_grad():

#         generated = netG(
#             fixed_noise
#         )

#     grid = make_grid(
#         generated,
#         nrow=2,
#         normalize=True,
#         value_range=(-1, 1)
#     )

#     sample_path = os.path.join(
#         OUTPUT_DIR,
#         f"epoch_{epoch + 1:03d}.png"
#     )

#     save_image(
#         grid,
#         sample_path
#     )

#     print(
#         "Generated samples saved:",
#         sample_path
#     )

#     # ========================================================
#     # CHECKPOINT
#     # ========================================================

#     checkpoint_path = os.path.join(
#         CHECKPOINT_DIR,
#         f"dcgan1_{CLASS_NAME}_epoch_{epoch + 1:03d}.pth"
#     )

#     torch.save(
#         {
#             "epoch": epoch + 1,
#             "class_name": CLASS_NAME,
#             "class_label": CLASS_LABEL,
#             "generator_state_dict": netG.state_dict(),
#             "discriminator_state_dict": netD.state_dict(),
#             "optimizerG_state_dict": optimizerG.state_dict(),
#             "optimizerD_state_dict": optimizerD.state_dict(),
#             "G_loss": avg_G_loss,
#             "D_loss": avg_D_loss,
#         },
#         checkpoint_path
#     )

#     print(
#         "Checkpoint saved:",
#         checkpoint_path
#     )


# print()
# print("=" * 60)
# print("GLIOMA DCGAN-1 SMOKE TEST COMPLETE")
# print("=" * 60)

import os
import sys
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)


# ============================================================
# IMPORTS
# ============================================================

from data.datasets import BrainMRIDataset

from models.dcgan1 import (
    Generator,
    Discriminator,
    NZ,
    weights_init
)


# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# CLASS
# ------------------------------------------------------------

CLASS_NAME = "pituitary"
CLASS_LABEL = 3


# ------------------------------------------------------------
# TRAINING
# ------------------------------------------------------------

BATCH_SIZE = 16

# Total target epoch
#
# Your PC:
#     EPOCHS = 15
#
# Friend's GPU PC:
#     EPOCHS = 1000
#
EPOCHS = 5


# ------------------------------------------------------------
# BATCH LIMIT
# ------------------------------------------------------------

# None = use ALL batches
#
# For smoke test:
#     MAX_BATCHES = 10
#
MAX_BATCHES = None


# ------------------------------------------------------------
# OPTIMIZATION
# ------------------------------------------------------------

LR = 0.0002
BETA1 = 0.5


# ------------------------------------------------------------
# CHECKPOINT RESUME
# ------------------------------------------------------------

# First training:
#     RESUME_PATH = None
#
# Continue from epoch 15:
#     RESUME_PATH = r"...\dcgan1_glioma_epoch_015.pth"
#
RESUME_PATH = None


# ------------------------------------------------------------
# SAVE FREQUENCY
# ------------------------------------------------------------

# Save a permanent checkpoint every N epochs.
#
# IMPORTANT:
# We do NOT save a huge checkpoint at every epoch.
#
CHECKPOINT_EVERY = 5

# Save generated sample every N epochs
SAMPLE_EVERY = 1


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# PATHS
# ============================================================

CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "splits",
    "train.csv"
)

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "images",
    "train"
)


OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "dcgan1",
    CLASS_NAME
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "dcgan1",
    CLASS_NAME
)

LOSS_FILE = os.path.join(
    OUTPUT_DIR,
    "loss_history.csv"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)


# ============================================================
# DATASET
# ============================================================

dataset = BrainMRIDataset(
    CSV_PATH,
    IMAGE_DIR,
    class_label=CLASS_LABEL
)


# ============================================================
# DATALOADER
# ============================================================

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# ============================================================
# MODELS
# ============================================================

netG = Generator().to(DEVICE)
netD = Discriminator().to(DEVICE)


# ============================================================
# INITIALIZE WEIGHTS
# ============================================================

netG.apply(weights_init)
netD.apply(weights_init)


# ============================================================
# LOSS
# ============================================================

criterion = nn.BCELoss()


# ============================================================
# OPTIMIZERS
# ============================================================

optimizerG = optim.Adam(
    netG.parameters(),
    lr=LR,
    betas=(BETA1, 0.999)
)

optimizerD = optim.Adam(
    netD.parameters(),
    lr=LR,
    betas=(BETA1, 0.999)
)


# ============================================================
# FIXED NOISE
# ============================================================

fixed_noise = torch.randn(
    4,
    NZ,
    1,
    1,
    device=DEVICE
)


# ============================================================
# RESUME
# ============================================================

start_epoch = 0


if RESUME_PATH is not None:

    print()
    print("=" * 60)
    print("LOADING CHECKPOINT")
    print("=" * 60)

    print("Checkpoint:", RESUME_PATH)

    checkpoint = torch.load(
        RESUME_PATH,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Generator
    # --------------------------------------------------------

    netG.load_state_dict(
        checkpoint["generator_state_dict"]
    )

    # --------------------------------------------------------
    # Discriminator
    # --------------------------------------------------------

    netD.load_state_dict(
        checkpoint["discriminator_state_dict"]
    )

    # --------------------------------------------------------
    # Generator optimizer
    # --------------------------------------------------------

    optimizerG.load_state_dict(
        checkpoint["optimizerG_state_dict"]
    )

    # --------------------------------------------------------
    # Discriminator optimizer
    # --------------------------------------------------------

    optimizerD.load_state_dict(
        checkpoint["optimizerD_state_dict"]
    )

    # --------------------------------------------------------
    # Epoch
    # --------------------------------------------------------

    start_epoch = checkpoint["epoch"]

    print(
        f"Checkpoint epoch : {start_epoch}"
    )

    print(
        f"Will continue from epoch {start_epoch + 1}"
    )

    print("=" * 60)


# ============================================================
# TRAINING INFORMATION
# ============================================================

print()
print("=" * 60)
print("DCGAN-1 CLASS-SPECIFIC TRAINING")
print("=" * 60)

print("Class         :", CLASS_NAME)
print("Class label   :", CLASS_LABEL)
print("Device        :", DEVICE)
print("Dataset size  :", len(dataset))
print("Batch size    :", BATCH_SIZE)
print("Total epochs  :", EPOCHS)
print("Starting epoch:", start_epoch + 1)
print("Max batches   :", MAX_BATCHES)
print("Learning rate :", LR)
print("=" * 60)


# ============================================================
# LOSS CSV INITIALIZATION
# ============================================================

if not os.path.exists(LOSS_FILE):

    with open(
        LOSS_FILE,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "epoch",
                "avg_D_loss",
                "avg_G_loss"
            ]
        )


# ============================================================
# TRAINING LOOP
# ============================================================

for epoch in range(
    start_epoch,
    EPOCHS
):

    netG.train()
    netD.train()

    running_D_loss = 0.0
    running_G_loss = 0.0

    batches_processed = 0

    print()
    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    # --------------------------------------------------------
    # BATCH LOOP
    # --------------------------------------------------------

    for batch_idx, batch in enumerate(loader):

        if (
            MAX_BATCHES is not None
            and batch_idx >= MAX_BATCHES
        ):
            break

        real_images = batch["image"].to(
            DEVICE
        )

        current_batch_size = (
            real_images.size(0)
        )

        # ====================================================
        # TRAIN DISCRIMINATOR
        # ====================================================

        netD.zero_grad()

        # Real = 1
        real_labels = torch.ones(
            current_batch_size,
            1,
            device=DEVICE
        )

        # Fake = 0
        fake_labels = torch.zeros(
            current_batch_size,
            1,
            device=DEVICE
        )

        # ----------------------------------------------------
        # Real images
        # ----------------------------------------------------

        output_real = netD(
            real_images
        )

        lossD_real = criterion(
            output_real,
            real_labels
        )

        lossD_real.backward()

        # ----------------------------------------------------
        # Fake images
        # ----------------------------------------------------

        noise = torch.randn(
            current_batch_size,
            NZ,
            1,
            1,
            device=DEVICE
        )

        fake_images = netG(
            noise
        )

        output_fake = netD(
            fake_images.detach()
        )

        lossD_fake = criterion(
            output_fake,
            fake_labels
        )

        lossD_fake.backward()

        # ----------------------------------------------------
        # Total D loss
        # ----------------------------------------------------

        lossD = (
            lossD_real
            + lossD_fake
        )

        optimizerD.step()

        # ====================================================
        # TRAIN GENERATOR
        # ====================================================

        netG.zero_grad()

        output_fake_for_G = netD(
            fake_images
        )

        # Generator wants D to classify fake as real
        lossG = criterion(
            output_fake_for_G,
            real_labels
        )

        lossG.backward()

        optimizerG.step()

        # ====================================================
        # STATISTICS
        # ====================================================

        running_D_loss += lossD.item()
        running_G_loss += lossG.item()

        batches_processed += 1

        print(
            f"Batch {batch_idx + 1:03d} "
            f"D {lossD.item():.4f} "
            f"G {lossG.item():.4f}"
        )

    # ========================================================
    # AVERAGE LOSS
    # ========================================================

    if batches_processed == 0:

        print(
            "ERROR: No batches were processed."
        )

        break

    avg_D_loss = (
        running_D_loss
        / batches_processed
    )

    avg_G_loss = (
        running_G_loss
        / batches_processed
    )

    print()
    print(
        f"Average D loss: {avg_D_loss:.4f}"
    )

    print(
        f"Average G loss: {avg_G_loss:.4f}"
    )

    # ========================================================
    # SAVE LOSS HISTORY
    # ========================================================

    with open(
        LOSS_FILE,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                epoch + 1,
                avg_D_loss,
                avg_G_loss
            ]
        )

    # ========================================================
    # GENERATE SAMPLE
    # ========================================================

    if (
        (epoch + 1) % SAMPLE_EVERY == 0
        or epoch + 1 == EPOCHS
    ):

        netG.eval()

        with torch.no_grad():

            generated = netG(
                fixed_noise
            )

        grid = make_grid(
            generated,
            nrow=2,
            normalize=True,
            value_range=(-1, 1)
        )

        sample_path = os.path.join(
            OUTPUT_DIR,
            f"epoch_{epoch + 1:03d}.png"
        )

        save_image(
            grid,
            sample_path
        )

        print(
            "Generated samples saved:",
            sample_path
        )

    # ========================================================
    # CHECKPOINT DATA
    # ========================================================

    checkpoint_data = {

        "epoch": epoch + 1,

        "class_name": CLASS_NAME,
        "class_label": CLASS_LABEL,

        "generator_state_dict":
            netG.state_dict(),

        "discriminator_state_dict":
            netD.state_dict(),

        "optimizerG_state_dict":
            optimizerG.state_dict(),

        "optimizerD_state_dict":
            optimizerD.state_dict(),

        "G_loss": avg_G_loss,
        "D_loss": avg_D_loss,

        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "beta1": BETA1
    }

    # ========================================================
    # LATEST CHECKPOINT
    # ========================================================

    latest_path = os.path.join(
        CHECKPOINT_DIR,
        "latest.pth"
    )

    torch.save(
        checkpoint_data,
        latest_path
    )

    print(
        "Latest checkpoint saved:",
        latest_path
    )

    # ========================================================
    # PERIODIC PERMANENT CHECKPOINT
    # ========================================================

    if (
        (epoch + 1) % CHECKPOINT_EVERY == 0
        or epoch + 1 == EPOCHS
    ):

        epoch_checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            f"dcgan1_{CLASS_NAME}_epoch_{epoch + 1:03d}.pth"
        )

        torch.save(
            checkpoint_data,
            epoch_checkpoint_path
        )

        print(
            "Permanent checkpoint saved:",
            epoch_checkpoint_path
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print("Class:", CLASS_NAME)
print("Final epoch:", EPOCHS)

print()
print("Outputs:")
print(OUTPUT_DIR)

print()
print("Checkpoints:")
print(CHECKPOINT_DIR)

print()
print("Loss history:")
print(LOSS_FILE)

print("=" * 60)