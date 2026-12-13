import math
import torch
import torch.nn as nn


# ============================================================
# OPTIMIZABLE IMAGE
# ============================================================

class OptimizableImage(nn.Module):

    def __init__(
        self,
        initial_image,
        epsilon=1e-4
    ):

        super().__init__()

        if not isinstance(
            initial_image,
            torch.Tensor
        ):

            raise TypeError(
                "Initial image must be a tensor."
            )

        if initial_image.ndim != 4:

            raise ValueError(
                "Image must have shape [B, C, H, W]."
            )

        if initial_image.numel() == 0:

            raise ValueError(
                "Image cannot be empty."
            )

        if not torch.is_floating_point(
            initial_image
        ):

            raise TypeError(
                "Image must be floating-point."
            )

        if not torch.isfinite(
            initial_image
        ).all():

            raise ValueError(
                "Image contains NaN or Inf."
            )

        if (
            initial_image.min() < 0
            or initial_image.max() > 1
        ):

            raise ValueError(
                "Image must be in [0, 1]."
            )

        if not 0 < epsilon < 0.5:

            raise ValueError(
                "Epsilon must be between 0 and 0.5."
            )


        # Avoid infinite logits at 0 and 1.

        image = initial_image.detach().clone()

        image = image.clamp(
            epsilon,
            1.0 - epsilon
        )


        # Inverse sigmoid transformation.

        logits = torch.logit(image)


        # Trainable image representation.

        self.logits = nn.Parameter(logits)


    def forward(self):

        return torch.sigmoid(
            self.logits
        )


# ============================================================
# L-BFGS IMAGE OPTIMIZER
# ============================================================

class LBFGSImageOptimizer:

    def __init__(
        self,
        initial_image,
        learning_rate=1.0,
        max_iter=5,
        history_size=20,
        line_search_fn="strong_wolfe"
    ):

        if (
            not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):

            raise ValueError(
                "Learning rate must be finite and positive."
            )

        if max_iter < 1:

            raise ValueError(
                "max_iter must be positive."
            )

        if history_size < 1:

            raise ValueError(
                "history_size must be positive."
            )


        self.image_model = OptimizableImage(
            initial_image
        )


        self.optimizer = torch.optim.LBFGS(
            self.image_model.parameters(),
            lr=learning_rate,
            max_iter=max_iter,
            history_size=history_size,
            line_search_fn=line_search_fn
        )


        self.optimizer_steps = 0

        self.closure_evaluations = 0

        self.history = []


    # ========================================================
    # GET CURRENT IMAGE
    # ========================================================

    def get_image(self):

        return self.image_model()


    # ========================================================
    # OPTIMIZATION STEP
    # ========================================================

    def step(self, objective):

        if not callable(objective):

            raise TypeError(
                "Objective must be callable."
            )


        def closure():

            self.optimizer.zero_grad(
                set_to_none=True
            )

            image = self.get_image()

            loss = objective(image)

            if not isinstance(loss, torch.Tensor):

                raise TypeError(
                    "Objective must return a tensor."
                )

            if loss.ndim != 0:

                raise ValueError(
                    "Objective must return a scalar."
                )

            if not torch.isfinite(loss):

                raise ValueError(
                    "Loss is not finite."
                )

            loss.backward()


            gradient = self.image_model.logits.grad

            if gradient is None:

                raise RuntimeError(
                    "Image gradient is missing."
                )

            if not torch.isfinite(gradient).all():

                raise RuntimeError(
                    "Image gradient is not finite."
                )


            self.closure_evaluations += 1

            return loss


        # L-BFGS may evaluate the closure multiple times.

        self.optimizer.step(closure)

        self.optimizer_steps += 1


        # Evaluate the updated image.
        # LBFGS.step() itself returns the original loss,
        # not necessarily the final updated loss.

        with torch.no_grad():

            image = self.get_image()

            final_loss = objective(image)

            if not torch.isfinite(final_loss):

                raise ValueError(
                    "Final loss is not finite."
                )


        record = {

            "step": self.optimizer_steps,

            "closure_evaluations":
                self.closure_evaluations,

            "loss": final_loss.item(),
        }

        self.history.append(record)

        return record


    # ========================================================
    # RETURN FINAL IMAGE
    # ========================================================

    @torch.no_grad()
    def get_final_image(self):

        return self.get_image().detach().clone()