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
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, PROJECT_ROOT)


from data.datasets import BrainMRIDataset
from models.wgan import Generator, Critic, NZ, weights_init
from training.wgan_utils import gradient_penalty


# ============================================================
# CONFIG
# ============================================================

CLASS_NAME = "glioma"
CLASS_LABEL = 2

BATCH_SIZE = 16


EPOCHS = 5

MAX_BATCHES = None
# None = full epoch
# Example: 10 = only first 10 batches

LR = 0.0002

BETA1 = 0.0
BETA2 = 0.9

LAMBDA_GP = 10.0

CHECKPOINT_EVERY = 5

SAMPLE_EVERY = 1

NUM_SAMPLE_IMAGES = 16
N_CRITIC = 5

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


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
    "wgan",
    CLASS_NAME
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "wgan",
    CLASS_NAME
)

LOSS_FILE = os.path.join(
    CHECKPOINT_DIR,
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
# RESUME
# ============================================================

RESUME_PATH = None

# Example:
#
# RESUME_PATH = os.path.join(
#     CHECKPOINT_DIR,
#     "wgan_glioma_epoch_005.pth"
# )


# ============================================================
# HELPER: SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    generator,
    critic,
    optimizer_G,
    optimizer_C,
    avg_critic,
    avg_generator,
    avg_gp
):

    checkpoint = {
        "epoch": epoch,

        "generator_state_dict":
            generator.state_dict(),

        "critic_state_dict":
            critic.state_dict(),

        "optimizer_G_state_dict":
            optimizer_G.state_dict(),

        "optimizer_C_state_dict":
            optimizer_C.state_dict(),

        "avg_critic_loss":
            avg_critic,

        "avg_generator_loss":
            avg_generator,

        "avg_gradient_penalty":
            avg_gp,

        "class_name":
            CLASS_NAME,

        "class_label":
            CLASS_LABEL,

        "lambda_gp":
            LAMBDA_GP,

        "learning_rate":
            LR
    }

    torch.save(
        checkpoint,
        path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("WGAN CLASS-SPECIFIC TRAINING")
    print("=" * 60)

    print(
        "Class         :",
        CLASS_NAME
    )

    print(
        "Class label   :",
        CLASS_LABEL
    )

    print(
        "Device        :",
        DEVICE
    )

    if torch.cuda.is_available():

        print(
            "GPU           :",
            torch.cuda.get_device_name(0)
        )

        print(
            "CUDA version  :",
            torch.version.cuda
        )

    print(
        "Batch size    :",
        BATCH_SIZE
    )

    print(
        "Total epochs  :",
        EPOCHS
    )

    print(
        "Max batches   :",
        MAX_BATCHES
    )

    print(
        "Learning rate :",
        LR
    )

    print(
        "Lambda GP     :",
        LAMBDA_GP
    )

    print("=" * 60)


    # ========================================================
    # DATASET
    # ========================================================

    dataset = BrainMRIDataset(
        csv_file=CSV_FILE,
        image_dir=IMAGE_DIR,
        class_label=CLASS_LABEL
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(
        "\nDataset size  :",
        len(dataset)
    )


    # ========================================================
    # MODELS
    # ========================================================

    generator = Generator().to(DEVICE)

    critic = Critic().to(DEVICE)

    generator.apply(weights_init)
    critic.apply(weights_init)


    # ========================================================
    # OPTIMIZERS
    # ========================================================

    optimizer_G = optim.Adam(
        generator.parameters(),
        lr=LR,
        betas=(BETA1, BETA2)
    )

    optimizer_C = optim.Adam(
        critic.parameters(),
        lr=LR,
        betas=(BETA1, BETA2)
    )


    # ========================================================
    # FIXED NOISE
    # ========================================================

    fixed_noise = torch.randn(
        NUM_SAMPLE_IMAGES,
        NZ,
        1,
        1,
        device=DEVICE
    )


    # ========================================================
    # RESUME
    # ========================================================

    start_epoch = 0

    if RESUME_PATH is not None:

        print(
            "\nLoading checkpoint:"
        )

        print(
            RESUME_PATH
        )

        checkpoint = torch.load(
            RESUME_PATH,
            map_location=DEVICE
        )

        generator.load_state_dict(
            checkpoint["generator_state_dict"]
        )

        critic.load_state_dict(
            checkpoint["critic_state_dict"]
        )

        optimizer_G.load_state_dict(
            checkpoint["optimizer_G_state_dict"]
        )

        optimizer_C.load_state_dict(
            checkpoint["optimizer_C_state_dict"]
        )

        start_epoch = checkpoint["epoch"]

        print(
            "Resuming from epoch:",
            start_epoch
        )


    # ========================================================
    # LOSS CSV
    # ========================================================

    if not os.path.exists(LOSS_FILE):

        with open(
            LOSS_FILE,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "epoch",
                "critic_loss",
                "generator_loss",
                "gradient_penalty"
            ])


    # ========================================================
    # TRAINING
    # ========================================================

    for epoch in range(
        start_epoch,
        EPOCHS
    ):

        generator.train()
        critic.train()

        critic_losses = []
        generator_losses = []
        gp_values = []


        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
        )


        # ----------------------------------------------------
        # BATCH LOOP
        # ----------------------------------------------------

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


            # =================================================
            # CRITIC UPDATE
            # =================================================

            optimizer_C.zero_grad(
                set_to_none=True
            )


            # -------------------------------------------------
            # Real
            # -------------------------------------------------

            critic_real = critic(
                real_images
            )


            # -------------------------------------------------
            # Fake
            # -------------------------------------------------

            noise = torch.randn(
                current_batch_size,
                NZ,
                1,
                1,
                device=DEVICE
            )

            fake_images = generator(
                noise
            )


            critic_fake = critic(
                fake_images.detach()
            )


            # -------------------------------------------------
            # Wasserstein loss
            # -------------------------------------------------

            wasserstein_loss = (
                critic_fake.mean()
                - critic_real.mean()
            )


            # -------------------------------------------------
            # Gradient penalty
            # -------------------------------------------------

            gp = gradient_penalty(
                critic,
                real_images,
                fake_images.detach(),
                DEVICE
            )


            # -------------------------------------------------
            # Total critic loss
            # -------------------------------------------------

            critic_loss = (
                wasserstein_loss
                + LAMBDA_GP * gp
            )


            critic_loss.backward()

            optimizer_C.step()


            # =================================================
            # GENERATOR UPDATE
            # =================================================

            optimizer_G.zero_grad(
                set_to_none=True
            )


            critic_fake_for_G = critic(
                fake_images
            )


            generator_loss = (
                -critic_fake_for_G.mean()
            )


            generator_loss.backward()

            optimizer_G.step()


            # =================================================
            # STORE LOSSES
            # =================================================

            critic_losses.append(
                critic_loss.item()
            )

            generator_losses.append(
                generator_loss.item()
            )

            gp_values.append(
                gp.item()
            )


            # =================================================
            # PROGRESS
            # =================================================

            if (
                batch_idx == 0
                or (batch_idx + 1) % 10 == 0
            ):

                print(
                    f"Batch {batch_idx + 1:03d} "
                    f"C {critic_loss.item():.4f} "
                    f"G {generator_loss.item():.4f} "
                    f"GP {gp.item():.4f}"
                )


        # ====================================================
        # EPOCH AVERAGES
        # ====================================================

        avg_critic = sum(
            critic_losses
        ) / len(critic_losses)

        avg_generator = sum(
            generator_losses
        ) / len(generator_losses)

        avg_gp = sum(
            gp_values
        ) / len(gp_values)


        print(
            f"\nEpoch {epoch + 1} "
            f"Avg C {avg_critic:.4f} "
            f"Avg G {avg_generator:.4f} "
            f"Avg GP {avg_gp:.4f}"
        )


        # ====================================================
        # LOSS CSV
        # ====================================================

        with open(
            LOSS_FILE,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch + 1,
                avg_critic,
                avg_generator,
                avg_gp
            ])


        # ====================================================
        # GENERATED SAMPLES
        # ====================================================

        if (
            (epoch + 1) % SAMPLE_EVERY == 0
        ):

            generator.eval()

            with torch.no_grad():

                samples = generator(
                    fixed_noise
                )

            sample_path = os.path.join(
                OUTPUT_DIR,
                f"epoch_{epoch + 1:03d}.png"
            )

            save_image(
                samples,
                sample_path,
                nrow=4,
                normalize=True,
                value_range=(-1, 1)
            )

            print(
                "Generated samples saved:",
                sample_path
            )


        # ====================================================
        # LATEST CHECKPOINT
        # ====================================================

        latest_path = os.path.join(
            CHECKPOINT_DIR,
            "latest.pth"
        )

        save_checkpoint(
            latest_path,
            epoch + 1,
            generator,
            critic,
            optimizer_G,
            optimizer_C,
            avg_critic,
            avg_generator,
            avg_gp
        )


        # ====================================================
        # PERMANENT CHECKPOINT
        # ====================================================

        if (
            (epoch + 1) % CHECKPOINT_EVERY == 0
            or (epoch + 1) == EPOCHS
        ):

            checkpoint_path = os.path.join(
                CHECKPOINT_DIR,
                f"wgan_{CLASS_NAME}_epoch_{epoch + 1:03d}.pth"
            )

            save_checkpoint(
                checkpoint_path,
                epoch + 1,
                generator,
                critic,
                optimizer_G,
                optimizer_C,
                avg_critic,
                avg_generator,
                avg_gp
            )

            print(
                "Checkpoint saved:",
                checkpoint_path
            )


    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "WGAN TRAINING COMPLETE"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()