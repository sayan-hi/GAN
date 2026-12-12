import os
import torch
import numpy as np
from PIL import Image
import sys
import os
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from models.dcgan1 import Generator as DCGAN1Generator
from models.dcgan2 import Generator as DCGAN2Generator
from models.wgan import Generator as WGANGenerator


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NZ = 100

OUTPUT_DIR = "outputs/aggregation_inputs/glioma"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# CHECKPOINTS
# ============================================================

DCGAN1_CHECKPOINT = (
    r"checkpoints\dcgan1\glioma"
    r"\dcgan1_glioma_epoch_005.pth"
)

DCGAN2_CHECKPOINT = (
    r"checkpoints\dcgan2\glioma"
    r"\dcgan2_glioma_epoch_005.pth"
)

WGAN_CHECKPOINT = (
    r"checkpoints\wgan\glioma_v2"
    r"\wgan_glioma_epoch_005.pth"
)


# ============================================================
# LOAD GENERATOR
# ============================================================

def load_generator(
    model_type,
    checkpoint_path
):

    print(
        f"\nLoading {model_type}:"
    )

    print(
        checkpoint_path
    )

    if model_type == "dcgan1":

        generator = DCGAN1Generator(
            nz=NZ,
            ngf=64,
            nc=1
        )

    elif model_type == "dcgan2":

        generator = DCGAN2Generator()

    elif model_type == "wgan":

        generator = WGANGenerator()

    else:

        raise ValueError(
            f"Unknown model type: {model_type}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    generator.load_state_dict(
        checkpoint["generator_state_dict"]
    )

    generator = generator.to(
        DEVICE
    )

    generator.eval()

    print(
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    return generator


# ============================================================
# SAVE IMAGE
# ============================================================

def save_tensor_as_image(
    tensor,
    output_path
):

    # [-1, 1] → [0, 1]
    image = (
        tensor.detach()
        .cpu()
        .squeeze()
        .numpy()
    )

    image = (
        image + 1.0
    ) / 2.0

    image = np.clip(
        image,
        0.0,
        1.0
    )

    image = (
        image * 255
    ).astype(np.uint8)

    Image.fromarray(
        image,
        mode="L"
    ).save(
        output_path
    )


# ============================================================
# GENERATE ONE IMAGE
# ============================================================

def generate_one(
    generator,
    seed,
    output_name
):

    torch.manual_seed(seed)

    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(
            seed
        )

    z = torch.randn(
        1,
        NZ,
        1,
        1,
        device=DEVICE
    )

    with torch.no_grad():

        fake = generator(z)

    print(
        f"{output_name}: "
        f"shape={tuple(fake.shape)}, "
        f"min={fake.min().item():.4f}, "
        f"max={fake.max().item():.4f}"
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        output_name
    )

    save_tensor_as_image(
        fake[0],
        output_path
    )

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("GENERATING SINGLE GAN IMAGES")
print("=" * 60)

print(
    f"Device: {DEVICE}"
)


# ------------------------------------------------------------
# Load models
# ------------------------------------------------------------

dcgan1 = load_generator(
    "dcgan1",
    DCGAN1_CHECKPOINT
)

dcgan2 = load_generator(
    "dcgan2",
    DCGAN2_CHECKPOINT
)

wgan = load_generator(
    "wgan",
    WGAN_CHECKPOINT
)


# ------------------------------------------------------------
# Generate
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("GENERATING IMAGES")
print("-" * 60)

generate_one(
    dcgan1,
    seed=100,
    output_name="dcgan1.png"
)

generate_one(
    dcgan2,
    seed=100,
    output_name="dcgan2.png"
)

generate_one(
    wgan,
    seed=100,
    output_name="wgan.png"
)


print("\n" + "=" * 60)
print("GENERATION COMPLETE")
print("=" * 60)

print(
    f"\nOutput directory:\n"
    f"{OUTPUT_DIR}"
)