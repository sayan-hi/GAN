import time
import torch

from style_transfer.vgg19_features import (
    VGG19FeatureExtractor
)

from style_transfer.combined_loss import (
    CombinedLoss
)

from style_transfer.lbfgs_optimizer import (
    LBFGSImageOptimizer
)


# ============================================================
# NEURAL STYLE TRANSFER ENGINE
# ============================================================

class NeuralStyleTransferEngine:

    def __init__(
        self,
        device=None,
        content_weight=5.0,
        style_weight=100.0,
        tv_weight=0.001,
        layer_weights=None,
        learning_rate=1.0,
        max_iter=5,
        history_size=20
    ):

        # Automatic device selection.

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)


        # Load frozen VGG19.

        self.extractor = (
            VGG19FeatureExtractor()
            .to(self.device)
            .eval()
        )


        # Initialize combined loss.

        self.criterion = CombinedLoss(
            content_weight=content_weight,
            style_weight=style_weight,
            tv_weight=tv_weight,
            layer_weights=layer_weights
        ).to(self.device)


        # Store optimizer configuration.

        self.learning_rate = learning_rate

        self.max_iter = max_iter

        self.history_size = history_size


    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def validate_image(self, image, name):

        if not isinstance(image, torch.Tensor):

            raise TypeError(
                f"{name} must be a tensor."
            )

        if image.ndim != 4:

            raise ValueError(
                f"{name} must have shape [B, C, H, W]."
            )

        if image.shape[0] != 1:

            raise ValueError(
                f"{name} must contain exactly one image."
            )

        if image.shape[1] != 1:

            raise ValueError(
                f"{name} must be grayscale."
            )

        if min(image.shape[2:]) < 16:

            raise ValueError(
                f"{name} must be at least 16x16."
            )

        if not torch.is_floating_point(image):

            raise TypeError(
                f"{name} must be floating-point."
            )

        if not torch.isfinite(image).all():

            raise ValueError(
                f"{name} contains NaN or Inf."
            )

        if image.min() < 0 or image.max() > 1:

            raise ValueError(
                f"{name} must be in [0, 1]."
            )


    # ========================================================
    # LOSS EVALUATION
    # ========================================================

    @torch.no_grad()
    def evaluate_losses(
        self,
        image,
        targets
    ):

        features = self.extractor(image)

        total_loss, details = self.criterion(
            image,
            features,
            targets,
            return_details=True
        )

        record = {
            "total_loss": total_loss.item(),

            "content_loss":
                details["content_loss"].item(),

            "style_loss":
                details["style_loss"].item(),

            "tv_loss":
                details["tv_loss"].item(),

            "weighted_content":
                details["weighted_content"].item(),

            "weighted_style":
                details["weighted_style"].item(),

            "weighted_tv":
                details["weighted_tv"].item(),

            "style_layer_losses": {
                name: value.item()
                for name, value
                in details["style_layer_losses"].items()
            },
        }

        return record


    # ========================================================
    # NEURAL STYLE TRANSFER
    # ========================================================

    def transfer(
        self,
        content_image,
        style_image,
        num_steps=20,
        log_every=5,
        verbose=True
    ):

        start_time = time.perf_counter()


        # Validate configuration.

        if (
            not isinstance(num_steps, int)
            or num_steps < 1
        ):

            raise ValueError(
                "num_steps must be a positive integer."
            )

        if (
            not isinstance(log_every, int)
            or log_every < 1
        ):

            raise ValueError(
                "log_every must be a positive integer."
            )


        # Validate input images.

        self.validate_image(
            content_image,
            "Content image"
        )

        self.validate_image(
            style_image,
            "Style image"
        )

        if content_image.shape != style_image.shape:

            raise ValueError(
                "Content and style images "
                "must have identical shapes."
            )


        # Move images to the selected device.

        content_image = (
            content_image.detach()
            .clone()
            .to(
                device=self.device,
                dtype=torch.float32
            )
        )

        style_image = (
            style_image.detach()
            .clone()
            .to(
                device=self.device,
                dtype=torch.float32
            )
        )


        # ====================================================
        # PREPARE FIXED TARGETS
        # ====================================================

        with torch.no_grad():

            content_features = self.extractor(
                content_image
            )

            style_features = self.extractor(
                style_image
            )

            targets = self.criterion.prepare_targets(
                content_features,
                style_features
            )

        del content_features
        del style_features


        # ====================================================
        # INITIALIZE OPTIMIZER
        # ====================================================

        optimizer = LBFGSImageOptimizer(
            initial_image=content_image,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            history_size=self.history_size
        )


        # ====================================================
        # OBJECTIVE FUNCTION
        # ====================================================

        def objective(image):

            features = self.extractor(image)

            loss = self.criterion(
                image,
                features,
                targets
            )

            return loss


        # ====================================================
        # INITIAL LOSS EVALUATION
        # ====================================================

        initial_image = optimizer.get_final_image()

        initial_losses = self.evaluate_losses(
            initial_image,
            targets
        )

        history = [
            {
                "step": 0,
                "closure_evaluations": 0,
                **initial_losses
            }
        ]


        # Track the best observed image.

        best_image = initial_image.clone()

        best_loss = initial_losses["total_loss"]

        best_step = 0


        if verbose:

            print("=" * 60)
            print("NEURAL STYLE TRANSFER")
            print("=" * 60)

            print("Device:", self.device)

            print(
                "Image shape:",
                tuple(content_image.shape)
            )

            print(
                "Optimizer steps:",
                num_steps
            )

            print(
                "Initial loss:",
                initial_losses["total_loss"]
            )


        # ====================================================
        # OPTIMIZATION LOOP
        # ====================================================

        for step in range(1, num_steps + 1):

            optimizer.step(objective)

            current_image = (
                optimizer.get_final_image()
            )

            losses = self.evaluate_losses(
                current_image,
                targets
            )

            record = {
                "step": step,

                "closure_evaluations":
                    optimizer.closure_evaluations,

                **losses
            }

            history.append(record)


            # Save the best observed solution.

            if losses["total_loss"] < best_loss:

                best_loss = losses["total_loss"]

                best_image = current_image.clone()

                best_step = step


            # Display optimization progress.

            if verbose and (
                step % log_every == 0
                or step == 1
                or step == num_steps
            ):

                print(
                    f"Step {step:04d}/{num_steps:04d} | "
                    f"Total: {losses['total_loss']:.8f} | "
                    f"Content: {losses['content_loss']:.8f} | "
                    f"Style: {losses['style_loss']:.8f} | "
                    f"TV: {losses['tv_loss']:.8f} | "
                    f"Closures: "
                    f"{optimizer.closure_evaluations}"
                )


        # ====================================================
        # FINAL RESULT
        # ====================================================

        final_image = best_image.detach().clone()

        final_losses = self.evaluate_losses(
            final_image,
            targets
        )

        elapsed_time = (
            time.perf_counter() - start_time
        )


        if verbose:

            print("\n" + "=" * 60)

            print("STYLE TRANSFER COMPLETED")

            print("Best step:", best_step)

            print(
                "Initial loss:",
                initial_losses["total_loss"]
            )

            print(
                "Best loss:",
                final_losses["total_loss"]
            )

            print(
                "Closure evaluations:",
                optimizer.closure_evaluations
            )

            print(
                "Execution time:",
                f"{elapsed_time:.2f} seconds"
            )

            print("=" * 60)


        return {

            "image": final_image.cpu(),

            "initial_image":
                initial_image.detach().cpu(),

            "last_image":
                optimizer.get_final_image().cpu(),

            "history": history,

            "initial_losses": initial_losses,

            "final_losses": final_losses,

            "best_step": best_step,

            "optimizer_steps":
                optimizer.optimizer_steps,

            "closure_evaluations":
                optimizer.closure_evaluations,

            "execution_time_seconds":
                elapsed_time,

            "device": str(self.device),

            "config": {

                "content_weight":
                    self.criterion.content_weight,

                "style_weight":
                    self.criterion.style_weight,

                "tv_weight":
                    self.criterion.tv_weight,

                "layer_weights":
                    self.criterion.style_criterion
                    .layer_weights.copy(),

                "learning_rate":
                    self.learning_rate,

                "max_iter":
                    self.max_iter,

                "history_size":
                    self.history_size,

                "num_steps":
                    num_steps,

                "initialization":
                    "content_image_sigmoid_logits",

                "epsilon": 1e-4,

                "line_search_fn":
                    "strong_wolfe",
            }
        }