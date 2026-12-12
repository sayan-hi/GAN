import torch
from torch import autograd


def gradient_penalty(critic, real_images, fake_images, device):
    """
    Compute WGAN gradient penalty.

    real_images: [B, 1, 128, 128]
    fake_images: [B, 1, 128, 128]
    """

    batch_size = real_images.size(0)

    # Random interpolation coefficient
    epsilon = torch.rand(
        batch_size,
        1,
        1,
        1,
        device=device
    )

    # Interpolate between real and fake
    interpolated = (
        epsilon * real_images
        + (1 - epsilon) * fake_images
    )

    interpolated.requires_grad_(True)

    # Critic score
    critic_output = critic(interpolated)

    # Gradient of critic output w.r.t. interpolated image
    gradients = autograd.grad(
        outputs=critic_output,
        inputs=interpolated,
        grad_outputs=torch.ones_like(critic_output),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    # Flatten spatial dimensions
    gradients = gradients.view(
        batch_size,
        -1
    )

    # L2 norm of gradient
    gradient_norm = gradients.norm(
        2,
        dim=1
    )

    # Gradient penalty
    penalty = (
        (gradient_norm - 1) ** 2
    ).mean()

    return penalty