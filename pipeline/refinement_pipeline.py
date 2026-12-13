
"""
AggrGAN Integrated Refinement Pipeline.

Stages:
    1. Input validation
    2. GAN image ranking
    3. Top-two image selection
    4. Edge-weighted aggregation
    5. Neural style transfer
    6. Quality evaluation
    7. Structured result generation

Default loss weights are provisional development
settings obtained from exploratory calibration.

This pipeline is intended for research use only.
"""

from dataclasses import dataclass, asdict
from collections.abc import Mapping
from time import perf_counter

import numpy as np
import torch

from aggregation.selector import (
    calculate_ssim,
    calculate_psnr,
    rank_generated_images,
)

from aggregation.edge_fusion import (
    aggregate_images_with_weights,
)

from style_transfer.nst_engine import (
    NeuralStyleTransferEngine,
)


# =========================================================
# PIPELINE CONFIGURATION
# =========================================================

@dataclass(frozen=True)
class RefinementConfig:

    selection_metric: str = "ssim"

    content_weight: float = 0.125
    style_weight: float = 100.0
    tv_weight: float = 10.0

    learning_rate: float = 1.0
    max_iter: int = 5
    history_size: int = 20

    num_steps: int = 20
    log_every: int = 5

    device: str | None = None

    def __post_init__(self):

        if self.selection_metric not in ("ssim", "psnr"):
            raise ValueError(
                "selection_metric must be 'ssim' or 'psnr'"
            )

        weights = [
            self.content_weight,
            self.style_weight,
            self.tv_weight,
        ]

        if not all(np.isfinite(w) for w in weights):
            raise ValueError("Loss weights must be finite")

        if any(w < 0 for w in weights):
            raise ValueError(
                "Loss weights must be non-negative"
            )

        if sum(weights) <= 0:
            raise ValueError(
                "At least one loss weight must be positive"
            )

        if (
            not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError(
                "learning_rate must be finite and positive"
            )

        integer_parameters = {
            "max_iter": self.max_iter,
            "history_size": self.history_size,
            "num_steps": self.num_steps,
            "log_every": self.log_every,
        }

        for name, value in integer_parameters.items():

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )


# =========================================================
# INTEGRATED REFINEMENT PIPELINE
# =========================================================

class AggrGANRefinementPipeline:

    def __init__(self, config=None):

        if config is None:
            config = RefinementConfig()

        if not isinstance(config, RefinementConfig):
            raise TypeError(
                "config must be a RefinementConfig instance"
            )

        self.config = config

        if config.device is None:

            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        else:
            self.device = str(torch.device(config.device))

        # Lazy initialization:
        # VGG-19 will be loaded only when required.
        self._nst_engine = None

    # =====================================================
    # NST ENGINE
    # =====================================================

    def get_nst_engine(self):

        if self._nst_engine is None:

            self._nst_engine = NeuralStyleTransferEngine(
                device=self.device,
                content_weight=self.config.content_weight,
                style_weight=self.config.style_weight,
                tv_weight=self.config.tv_weight,
                learning_rate=self.config.learning_rate,
                max_iter=self.config.max_iter,
                history_size=self.config.history_size,
            )

        return self._nst_engine

    # =====================================================
    # IMAGE VALIDATION
    # =====================================================

    @staticmethod
    def validate_image(image, name="image"):

        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"{name} must be a NumPy array"
            )

        if image.ndim != 2:
            raise ValueError(
                f"{name} must be a 2D grayscale image"
            )

        if min(image.shape) < 16:
            raise ValueError(
                f"{name} must be at least 16x16"
            )

        if not np.issubdtype(
            image.dtype,
            np.floating
        ):
            raise TypeError(
                f"{name} must contain floating-point values"
            )

        if not np.isfinite(image).all():
            raise ValueError(
                f"{name} contains NaN or infinity"
            )

        if image.min() < 0 or image.max() > 1:
            raise ValueError(
                f"{name} must have pixel values in [0, 1]"
            )

        return np.array(
            image,
            dtype=np.float32,
            copy=True,
        )

    # =====================================================
    # INPUT VALIDATION
    # =====================================================

    def validate_inputs(
        self,
        generated_images,
        reference_image,
    ):

        if not isinstance(generated_images, Mapping):
            raise TypeError(
                "generated_images must be a mapping"
            )

        if len(generated_images) < 2:
            raise ValueError(
                "At least two generated images are required"
            )

        reference = self.validate_image(
            reference_image,
            "reference_image",
        )

        validated = {}

        for model_name, image in generated_images.items():

            if (
                not isinstance(model_name, str)
                or not model_name.strip()
            ):
                raise ValueError(
                    "Model names must be non-empty strings"
                )

            image = self.validate_image(
                image,
                model_name,
            )

            if image.shape != reference.shape:
                raise ValueError(
                    f"{model_name}: image shape mismatch"
                )

            validated[model_name] = image

        return validated, reference

    # =====================================================
    # IMAGE CONVERSION
    # =====================================================

    @staticmethod
    def to_tensor(image):

        return (
            torch.from_numpy(
                np.ascontiguousarray(image)
            )
            .unsqueeze(0)
            .unsqueeze(0)
            .float()
        )

    @staticmethod
    def to_numpy(tensor):

        return (
            tensor.detach()
            .cpu()
            .squeeze(0)
            .squeeze(0)
            .numpy()
            .astype(np.float32, copy=True)
        )

    # =====================================================
    # QUALITY METRICS
    # =====================================================

    @staticmethod
    def calculate_metrics(reference, image):

        ssim = float(
            calculate_ssim(reference, image)
        )

        psnr = float(
            calculate_psnr(reference, image)
        )

        if not np.isfinite(ssim):
            raise RuntimeError("Non-finite SSIM")

        if np.isnan(psnr) or psnr == -np.inf:
            raise RuntimeError("Invalid PSNR")

        # Positive infinity is valid for identical images.

        return {
            "ssim": ssim,
            "psnr": psnr,
        }

    # =====================================================
    # PERCENTAGE REDUCTION
    # =====================================================

    @staticmethod
    def percentage_reduction(before, after):

        before = float(before)
        after = float(after)

        if before <= 1e-12:
            return None

        return (
            (before - after) / before
        ) * 100.0

    # =====================================================
    # GAN IMAGE RANKING
    # =====================================================

    def rank_images(
        self,
        generated_images,
        reference_image,
    ):

        model_names = list(generated_images.keys())

        images = [
            generated_images[name]
            for name in model_names
        ]

        ranked = rank_generated_images(
            reference_image,
            images,
            metric=self.config.selection_metric,
        )

        ranking = []

        for index, score in ranked:

            model_name = model_names[index]

            ranking.append({
                "model": model_name,
                "selection_score": float(score),
                "ssim": float(
                    calculate_ssim(
                        reference_image,
                        images[index],
                    )
                ),
                "psnr": float(
                    calculate_psnr(
                        reference_image,
                        images[index],
                    )
                ),
            })

        return ranking

    # =====================================================
    # IMAGE AGGREGATION
    # =====================================================

    def aggregate(
        self,
        generated_images,
        selected_models,
    ):

        image1 = generated_images[
            selected_models[0]
        ]

        image2 = generated_images[
            selected_models[1]
        ]

        aggregated, weight1, weight2 = (
            aggregate_images_with_weights(
            image1,
            image2,
    )
)

        aggregated = self.validate_image(
            aggregated,
            "aggregated_image",
        )

        if aggregated.shape != image1.shape:
            raise RuntimeError(
                "Aggregation output shape mismatch"
            )

        for weight in (weight1, weight2):

            if weight.shape != image1.shape:
                raise RuntimeError(
                    "Aggregation weight shape mismatch"
                )

            if not np.isfinite(weight).all():
                raise RuntimeError(
                    "Non-finite aggregation weights"
                )

            if weight.min() < 0 or weight.max() > 1:
                raise RuntimeError(
                    "Invalid aggregation weight range"
                )

        if not np.allclose(
            weight1 + weight2,
            1.0,
            atol=1e-6,
            rtol=0,
        ):
            raise RuntimeError(
                "Aggregation weights do not sum to one"
            )

        return aggregated, weight1, weight2

    # =====================================================
    # MAIN PIPELINE
    # =====================================================

    def run(
        self,
        generated_images,
        reference_image,
        style_image=None,
        verbose=True,
    ):

        start_time = perf_counter()

        # -------------------------------------------------
        # Stage 1: Validate inputs
        # -------------------------------------------------

        generated, reference = self.validate_inputs(
            generated_images,
            reference_image,
        )

        if style_image is None:

            style = reference.copy()

        else:

            style = self.validate_image(
                style_image,
                "style_image",
            )

            if style.shape != reference.shape:
                raise ValueError(
                    "Style image shape mismatch"
                )

        if verbose:

            print("=" * 65)
            print("AGGRGAN INTEGRATED REFINEMENT PIPELINE")
            print("=" * 65)
            print(f"Device: {self.device}")
            print(f"Image shape: {reference.shape}")
            print(f"Input models: {list(generated)}")
            print(
                "Selection metric:",
                self.config.selection_metric,
            )
            print("\n[PASS] Input validation")

        # -------------------------------------------------
        # Stage 2: Rank generated images
        # -------------------------------------------------

        ranking = self.rank_images(
            generated,
            reference,
        )

        selected_models = [
            ranking[0]["model"],
            ranking[1]["model"],
        ]

        if verbose:

            print("\nGAN IMAGE RANKING")

            for item in ranking:

                print(
                    f"{item['model']:12s} | "
                    f"SSIM: {item['ssim']:.6f} | "
                    f"PSNR: {item['psnr']:.6f}"
                )

            print(
                "\nSelected models:",
                selected_models,
            )

        # -------------------------------------------------
        # Stage 3: Edge-weighted aggregation
        # -------------------------------------------------

        aggregated, weight1, weight2 = self.aggregate(
            generated,
            selected_models,
        )

        aggregation_metrics = self.calculate_metrics(
            reference,
            aggregated,
        )

        if verbose:

            print("\n[PASS] Edge-weighted aggregation")

            print(
                "Aggregated SSIM:",
                aggregation_metrics["ssim"],
            )

            print(
                "Aggregated PSNR:",
                aggregation_metrics["psnr"],
            )

        # -------------------------------------------------
        # Stage 4: Neural style transfer
        # -------------------------------------------------

        content_tensor = self.to_tensor(
            aggregated
        )

        style_tensor = self.to_tensor(
            style
        )

        engine = self.get_nst_engine()

        nst_result = engine.transfer(
            content_image=content_tensor,
            style_image=style_tensor,
            num_steps=self.config.num_steps,
            log_every=self.config.log_every,
            verbose=verbose,
        )

        refined = self.to_numpy(
            nst_result["image"]
        )

        refined = self.validate_image(
            refined,
            "refined_image",
        )

        if refined.shape != aggregated.shape:
            raise RuntimeError(
                "Refined image shape mismatch"
            )

        if verbose:
            print("\n[PASS] Neural style transfer")

        # -------------------------------------------------
        # Stage 5: Quality evaluation
        # -------------------------------------------------

        refined_metrics = self.calculate_metrics(
            reference,
            refined,
        )

        preservation_metrics = self.calculate_metrics(
            aggregated,
            refined,
        )

        difference = np.abs(
            refined - aggregated
        )

        initial_losses = nst_result["initial_losses"]
        final_losses = nst_result["final_losses"]

        metrics = {

            "aggregation_vs_reference":
                aggregation_metrics,

            "refined_vs_reference":
                refined_metrics,

            "content_preservation":
                preservation_metrics,

            "style_loss_reduction_percent":
                self.percentage_reduction(
                    initial_losses["style_loss"],
                    final_losses["style_loss"],
                ),

            "tv_loss_reduction_percent":
                self.percentage_reduction(
                    initial_losses["tv_loss"],
                    final_losses["tv_loss"],
                ),

            "total_loss_reduction_percent":
                self.percentage_reduction(
                    initial_losses["total_loss"],
                    final_losses["total_loss"],
                ),

            "mean_absolute_pixel_change":
                float(difference.mean()),

            "max_absolute_pixel_change":
                float(difference.max()),

            "mean_pixel_change_8bit":
                float(difference.mean() * 255),

            "reference_ssim_change":
                refined_metrics["ssim"]
                - aggregation_metrics["ssim"],
        }

        execution_time = (
            perf_counter() - start_time
        )

        # -------------------------------------------------
        # Stage 6: Structured results
        # -------------------------------------------------

        result = {

            "aggregated_image": aggregated,

            "refined_image": refined,

            "absolute_difference": difference,

            "aggregation_weights": {
                selected_models[0]: weight1,
                selected_models[1]: weight2,
            },

            "selected_models": selected_models,

            "ranking": ranking,

            "metrics": metrics,

            "initial_losses": initial_losses,

            "final_losses": final_losses,

            "optimization_history":
                nst_result["history"],

            "best_step":
                nst_result["best_step"],

            "optimizer_steps":
                nst_result["optimizer_steps"],

            "closure_evaluations":
                nst_result["closure_evaluations"],

            "execution_time_seconds":
                execution_time,

            "nst_execution_time_seconds":
                nst_result["execution_time_seconds"],

            "config": asdict(self.config),

            "device": self.device,

            "reference_used_as_style":
                style_image is None,

            "research_use_only": True,
        }

        if verbose:

            print("\n" + "=" * 65)
            print("PIPELINE RESULTS")
            print("=" * 65)

            print(
                "Selected models:",
                selected_models,
            )

            print(
                "Content preservation SSIM:",
                preservation_metrics["ssim"],
            )

            print(
                "Style loss reduction (%):",
                metrics["style_loss_reduction_percent"],
            )

            print(
                "TV loss reduction (%):",
                metrics["tv_loss_reduction_percent"],
            )

            print(
                "Refined reference SSIM:",
                refined_metrics["ssim"],
            )

            print(
                "Execution time:",
                f"{execution_time:.2f} seconds",
            )

            print("\nPIPELINE EXECUTION COMPLETED")

        return result
