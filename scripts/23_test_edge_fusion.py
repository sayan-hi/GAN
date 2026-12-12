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
from aggregation.edge_fusion import (
    sobel_edge_map,
    gaussian_edge_intensity,
    calculate_edge_weights,
)


np.random.seed(42)

# Two synthetic 128x128 images
image1 = np.random.rand(128, 128).astype(np.float32)
image2 = np.random.rand(128, 128).astype(np.float32)


# Sobel
edge1 = sobel_edge_map(image1)
edge2 = sobel_edge_map(image2)


# Gaussian edge intensity
g1 = gaussian_edge_intensity(edge1)
g2 = gaussian_edge_intensity(edge2)


# Weights
w1, w2 = calculate_edge_weights(
    image1,
    image2
)


print("=" * 60)
print("EDGE FUSION TEST")
print("=" * 60)

print("\nEdge 1:")
print(
    "min =", edge1.min(),
    "max =", edge1.max(),
    "mean =", edge1.mean()
)

print("\nEdge 2:")
print(
    "min =", edge2.min(),
    "max =", edge2.max(),
    "mean =", edge2.mean()
)

print("\nGaussian intensity:")
print(
    "g1 mean =", g1.mean(),
    "g2 mean =", g2.mean()
)

print("\nWeights:")
print(
    "w1 min =", w1.min(),
    "max =", w1.max(),
    "mean =", w1.mean()
)

print(
    "w2 min =", w2.min(),
    "max =", w2.max(),
    "mean =", w2.mean()
)


# Important validation
weight_sum = w1 + w2

print("\nWeight sum:")
print(
    "min =", weight_sum.min(),
    "max =", weight_sum.max(),
    "mean =", weight_sum.mean()
)


# Numerical correctness
assert np.allclose(
    weight_sum,
    1.0,
    atol=1e-6
)

print("\n✓ w1 + w2 = 1 for every pixel")

print("\n" + "=" * 60)
print("EDGE FUSION TEST COMPLETE")
print("=" * 60)