import os
import sys
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from data.datasets import BrainMRIDataset
from models.dcgan2 import Generator, Discriminator, NZ, weights_init


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAME = "pituitary"
CLASS_LABEL = 3

BATCH_SIZE = 16

EPOCHS = 5
MAX_BATCHES = None

LR = 0.0002
BETA1 = 0.5

RESUME_PATH = None

CHECKPOINT_EVERY = 5
SAMPLE_EVERY = 1

NUM_SAMPLE_IMAGES = 16


# ============================================================
# PATHS
# ============================================================

CSV_FILE = os.path.join(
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
    "dcgan2",
    CLASS_NAME
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "dcgan2",
    CLASS_NAME
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("DCGAN-2 CLASS-SPECIFIC TRAINING")
    print("=" * 60)

    print("Class         :", CLASS_NAME)
    print("Class label   :", CLASS_LABEL)
    print("Device        :", DEVICE)
    print("Batch size    :", BATCH_SIZE)
    print("Total epochs  :", EPOCHS)
    print("Starting epoch: calculating...")
    print("Max batches   :", MAX_BATCHES)
    print("Learning rate :", LR)
    print("=" * 60)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = BrainMRIDataset(
        csv_file=CSV_FILE,
        image_dir=IMAGE_DIR,
        class_label=CLASS_LABEL
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    print("Dataset size  :", len(dataset))

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)

    # Fresh initialization
    G.apply(weights_init)
    D.apply(weights_init)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.BCELoss()

    # --------------------------------------------------------
    # Optimizers
    # --------------------------------------------------------

    optimizer_G = optim.Adam(
        G.parameters(),
        lr=LR,
        betas=(BETA1, 0.999)
    )

    optimizer_D = optim.Adam(
        D.parameters(),
        lr=LR,
        betas=(BETA1, 0.999)
    )

    # --------------------------------------------------------
    # Resume checkpoint
    # --------------------------------------------------------

    start_epoch = 0

    if RESUME_PATH is not None:

        print("\nLoading checkpoint:")
        print(RESUME_PATH)

        checkpoint = torch.load(
            RESUME_PATH,
            map_location=DEVICE
        )

        G.load_state_dict(
            checkpoint["generator_state_dict"]
        )

        D.load_state_dict(
            checkpoint["discriminator_state_dict"]
        )

        optimizer_G.load_state_dict(
            checkpoint["optimizer_g_state_dict"]
        )

        optimizer_D.load_state_dict(
            checkpoint["optimizer_d_state_dict"]
        )

        start_epoch = checkpoint["epoch"]

        print(
            "Checkpoint loaded successfully."
        )

        print(
            "Resuming from epoch:",
            start_epoch + 1
        )

    # --------------------------------------------------------
    # Fixed noise
    # --------------------------------------------------------

    fixed_noise = torch.randn(
        NUM_SAMPLE_IMAGES,
        NZ,
        1,
        1,
        device=DEVICE
    )

    # --------------------------------------------------------
    # Loss history
    # --------------------------------------------------------

    loss_history_path = os.path.join(
        OUTPUT_DIR,
        "loss_history.csv"
    )

    if not os.path.exists(loss_history_path):

        with open(
            loss_history_path,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "epoch",
                "d_loss",
                "g_loss"
            ])

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        start_epoch,
        EPOCHS
    ):

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
        )

        G.train()
        D.train()

        total_d_loss = 0.0
        total_g_loss = 0.0

        batches_done = 0

        for batch_idx, batch in enumerate(
            dataloader
        ):

            if (
                MAX_BATCHES is not None
                and batch_idx >= MAX_BATCHES
            ):
                break

            real_images = batch[
                "image"
            ].to(DEVICE)

            current_batch_size = (
                real_images.size(0)
            )

            # ------------------------------------------------
            # Labels
            # ------------------------------------------------

            real_labels = torch.ones(
                current_batch_size,
                1,
                device=DEVICE
            )

            fake_labels = torch.zeros(
                current_batch_size,
                1,
                device=DEVICE
            )

            # =================================================
            # DISCRIMINATOR
            # =================================================

            D.zero_grad()

            # Real
            output_real = D(
                real_images
            )

            loss_D_real = criterion(
                output_real,
                real_labels
            )

            loss_D_real.backward()

            # Fake
            noise = torch.randn(
                current_batch_size,
                NZ,
                1,
                1,
                device=DEVICE
            )

            fake_images = G(noise)

            output_fake = D(
                fake_images.detach()
            )

            loss_D_fake = criterion(
                output_fake,
                fake_labels
            )

            loss_D_fake.backward()

            loss_D = (
                loss_D_real
                + loss_D_fake
            )

            optimizer_D.step()

            # =================================================
            # GENERATOR
            # =================================================

            G.zero_grad()

            output_fake_for_G = D(
                fake_images
            )

            loss_G = criterion(
                output_fake_for_G,
                real_labels
            )

            loss_G.backward()

            optimizer_G.step()

            # ------------------------------------------------
            # Statistics
            # ------------------------------------------------

            total_d_loss += loss_D.item()
            total_g_loss += loss_G.item()

            batches_done += 1

            print(
                f"Batch {batch_idx + 1:03d} "
                f"D {loss_D.item():.4f} "
                f"G {loss_G.item():.4f}"
            )

        # ====================================================
        # EPOCH AVERAGES
        # ====================================================

        avg_d_loss = (
            total_d_loss / batches_done
        )

        avg_g_loss = (
            total_g_loss / batches_done
        )

        print(
            f"\nAverage D loss: {avg_d_loss:.4f}"
        )

        print(
            f"Average G loss: {avg_g_loss:.4f}"
        )

        # ----------------------------------------------------
        # Save loss history
        # ----------------------------------------------------

        with open(
            loss_history_path,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch + 1,
                avg_d_loss,
                avg_g_loss
            ])

        # ====================================================
        # GENERATE SAMPLE
        # ====================================================

        if (
            (epoch + 1) % SAMPLE_EVERY == 0
        ):

            G.eval()

            with torch.no_grad():

                samples = G(
                    fixed_noise
                )

            sample_path = os.path.join(
                OUTPUT_DIR,
                f"epoch_{epoch + 1:03d}.png"
            )

            save_image(
                samples,
                sample_path,
                normalize=True,
                nrow=4
            )

            print(
                "Generated samples saved:",
                sample_path
            )

            G.train()

        # ====================================================
        # LATEST CHECKPOINT
        # ====================================================

        latest_path = os.path.join(
            CHECKPOINT_DIR,
            "latest.pth"
        )

        torch.save(
            {
                "epoch": epoch + 1,

                "generator_state_dict":
                    G.state_dict(),

                "discriminator_state_dict":
                    D.state_dict(),

                "optimizer_g_state_dict":
                    optimizer_G.state_dict(),

                "optimizer_d_state_dict":
                    optimizer_D.state_dict(),

                "g_loss":
                    avg_g_loss,

                "d_loss":
                    avg_d_loss,

                "class_name":
                    CLASS_NAME,

                "class_label":
                    CLASS_LABEL
            },
            latest_path
        )

        print(
            "Latest checkpoint saved:",
            latest_path
        )

        # ====================================================
        # PERMANENT CHECKPOINT
        # ====================================================

        if (
            (epoch + 1) % CHECKPOINT_EVERY == 0
            or
            (epoch + 1) == EPOCHS
        ):

            checkpoint_path = os.path.join(
                CHECKPOINT_DIR,
                f"dcgan2_{CLASS_NAME}_epoch_{epoch + 1:03d}.pth"
            )

            torch.save(
                {
                    "epoch": epoch + 1,

                    "generator_state_dict":
                        G.state_dict(),

                    "discriminator_state_dict":
                        D.state_dict(),

                    "optimizer_g_state_dict":
                        optimizer_G.state_dict(),

                    "optimizer_d_state_dict":
                        optimizer_D.state_dict(),

                    "g_loss":
                        avg_g_loss,

                    "d_loss":
                        avg_d_loss,

                    "class_name":
                        CLASS_NAME,

                    "class_label":
                        CLASS_LABEL
                },
                checkpoint_path
            )

            print(
                "Permanent checkpoint saved:",
                checkpoint_path
            )

    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print("Class:", CLASS_NAME)
    print("Final epoch:", EPOCHS)

    print("\nOutputs:")
    print(OUTPUT_DIR)

    print("\nCheckpoints:")
    print(CHECKPOINT_DIR)

    print("\nLoss history:")
    print(loss_history_path)

    print("=" * 60)


if __name__ == "__main__":
    main()