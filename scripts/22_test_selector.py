import numpy as np
import sys
import os
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
    rank_generated_images,
    select_top_two,
)


# ---------------------------------------------------------
# Create a synthetic real image
# ---------------------------------------------------------

np.random.seed(42)

real_image = np.random.rand(128, 128).astype(np.float32)


# ---------------------------------------------------------
# Create 3 fake/generated images
# ---------------------------------------------------------

generated_1 = real_image + np.random.normal(
    0, 0.05, (128, 128)
).astype(np.float32)

generated_2 = real_image + np.random.normal(
    0, 0.15, (128, 128)
).astype(np.float32)

generated_3 = real_image + np.random.normal(
    0, 0.30, (128, 128)
).astype(np.float32)


generated_images = [
    np.clip(generated_1, 0.0, 1.0),
    np.clip(generated_2, 0.0, 1.0),
    np.clip(generated_3, 0.0, 1.0),
]


# ---------------------------------------------------------
# Test individual metrics
# ---------------------------------------------------------

print("=" * 60)
print("AGGREGATION SELECTOR TEST")
print("=" * 60)

for i, image in enumerate(generated_images):

    ssim = calculate_ssim(
        real_image,
        image
    )

    psnr = calculate_psnr(
        real_image,
        image
    )

    print(
        f"Generated {i + 1}: "
        f"SSIM = {ssim:.6f}, "
        f"PSNR = {psnr:.4f} dB"
    )


# ---------------------------------------------------------
# SSIM ranking
# ---------------------------------------------------------

ssim_ranking = rank_generated_images(
    real_image,
    generated_images,
    metric="ssim"
)

print("\nSSIM Ranking:")
print(ssim_ranking)


# ---------------------------------------------------------
# PSNR ranking
# ---------------------------------------------------------

psnr_ranking = rank_generated_images(
    real_image,
    generated_images,
    metric="psnr"
)

print("\nPSNR Ranking:")
print(psnr_ranking)


# ---------------------------------------------------------
# Select top 2 using SSIM
# ---------------------------------------------------------

top_two_ssim = select_top_two(
    real_image,
    generated_images,
    metric="ssim"
)

print("\nTop 2 using SSIM:")
print(top_two_ssim)


# ---------------------------------------------------------
# Select top 2 using PSNR
# ---------------------------------------------------------

top_two_psnr = select_top_two(
    real_image,
    generated_images,
    metric="psnr"
)

print("\nTop 2 using PSNR:")
print(top_two_psnr)


print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)