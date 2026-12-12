import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


from aggregation.edge_fusion import (
    sobel_edge_map,
    calculate_edge_weights,
    aggregate_images,
)


np.random.seed(42)

# ---------------------------------------------------------
# Create two synthetic images
# ---------------------------------------------------------

image1 = np.random.rand(128, 128).astype(np.float32)
image2 = np.random.rand(128, 128).astype(np.float32)


# ---------------------------------------------------------
# Calculate edge maps
# ---------------------------------------------------------

edge1 = sobel_edge_map(image1)
edge2 = sobel_edge_map(image2)


# ---------------------------------------------------------
# Calculate weights
# ---------------------------------------------------------

w1, w2 = calculate_edge_weights(
    image1,
    image2
)


# ---------------------------------------------------------
# Aggregate
# ---------------------------------------------------------

aggregated = aggregate_images(
    image1,
    image2
)


# ---------------------------------------------------------
# Print statistics
# ---------------------------------------------------------

print("=" * 60)
print("AGGREGATION TEST")
print("=" * 60)

print("\nImage 1:")
print(
    "shape =", image1.shape,
    "min =", image1.min(),
    "max =", image1.max()
)

print("\nImage 2:")
print(
    "shape =", image2.shape,
    "min =", image2.min(),
    "max =", image2.max()
)

print("\nAggregated:")
print(
    "shape =", aggregated.shape,
    "min =", aggregated.min(),
    "max =", aggregated.max(),
    "mean =", aggregated.mean(),
    "std =", aggregated.std()
)

print("\nWeights:")
print(
    "w1 mean =", w1.mean(),
    "w2 mean =", w2.mean()
)

print(
    "weight sum mean =",
    (w1 + w2).mean()
)


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

assert aggregated.shape == image1.shape

assert np.allclose(
    w1 + w2,
    1.0,
    atol=1e-6
)

assert np.isfinite(
    aggregated
).all()


print("\n✓ Shape check passed")
print("✓ Weight check passed")
print("✓ No NaN/Inf values")
print("✓ Aggregation successful")


# ---------------------------------------------------------
# Visualization
# ---------------------------------------------------------

fig, axes = plt.subplots(
    2,
    4,
    figsize=(12, 6)
)

axes[0, 0].imshow(
    image1,
    cmap="gray"
)
axes[0, 0].set_title("Image 1")

axes[0, 1].imshow(
    image2,
    cmap="gray"
)
axes[0, 1].set_title("Image 2")

axes[0, 2].imshow(
    edge1,
    cmap="gray"
)
axes[0, 2].set_title("Sobel 1")

axes[0, 3].imshow(
    edge2,
    cmap="gray"
)
axes[0, 3].set_title("Sobel 2")

axes[1, 0].imshow(
    w1,
    cmap="gray"
)
axes[1, 0].set_title("Weight 1")

axes[1, 1].imshow(
    w2,
    cmap="gray"
)
axes[1, 1].set_title("Weight 2")

axes[1, 2].imshow(
    aggregated,
    cmap="gray"
)
axes[1, 2].set_title("Aggregated")

axes[1, 3].imshow(
    w1 + w2,
    cmap="gray"
)
axes[1, 3].set_title("w1 + w2")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

output_path = (
    "outputs/"
    "aggregation_test.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print(
    f"\nVisualization saved to: {output_path}"
)

print("\n" + "=" * 60)
print("AGGREGATION TEST COMPLETE")
print("=" * 60)