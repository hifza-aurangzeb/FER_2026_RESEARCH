"""H-CCDC Stage-II class-conditional dynamic classifier.

H-CCDC preserves six CRRF anatomical regional states until class-conditioned
decision formation.

The reliability variables a, s, u, and rho are used only as detached
evidence-state descriptors. They are not classification gates and Stage-II
losses are not allowed to redefine their semantic meaning.

At initialization, the final dynamic-generator layer is exactly zero.
Therefore:

    delta_w == 0
    delta_b == 0

and the H-CCDC logits are exactly the genuine POSTER++ classifier logits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class HCCDCOutput:
    """Structured output of the H-CCDC Stage-II classifier."""

    logits: Tensor
    baseline_logits: Tensor

    region_tokens: Tensor
    attention: Tensor
    class_contexts: Tensor

    dynamic_weight: Tensor
    dynamic_bias: Tensor
    dynamic_logit_shift: Tensor

    regional_sufficiency_logits: Tensor
    dynamic_weight_penalty: Tensor


class HCCDC(nn.Module):
    """Class-conditional dynamic FER classifier.

    Frozen Stage-II structure:

        h*_r + [a_r,s_r,u_r,rho_r]
            -> region-preserving token t_r
            -> one learned query per class
            -> class-conditioned regional context c_k
            -> shared dynamic classifier generator
            -> delta_w_k, delta_b_k
            -> final class energy

    Reliability descriptors are detached before entering this module's
    learnable descriptor projection. Regional states remain differentiable.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 768,
        internal_dim: int = 256,
        num_classes: int = 7,
        num_regions: int = 6,
        descriptor_dim: int = 4,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        if embed_dim <= 0:
            raise ValueError(
                "embed_dim must be positive."
            )

        if internal_dim <= 0:
            raise ValueError(
                "internal_dim must be positive."
            )

        if num_classes <= 1:
            raise ValueError(
                "num_classes must exceed one."
            )

        if num_regions != 6:
            raise ValueError(
                "H-CCDC Stage-II is frozen to six regions."
            )

        if descriptor_dim != 4:
            raise ValueError(
                "H-CCDC descriptors are frozen to [a,s,u,rho]."
            )

        if eps <= 0.0:
            raise ValueError(
                "eps must be positive."
            )

        self.embed_dim = int(
            embed_dim
        )

        self.internal_dim = int(
            internal_dim
        )

        self.num_classes = int(
            num_classes
        )

        self.num_regions = int(
            num_regions
        )

        self.descriptor_dim = int(
            descriptor_dim
        )

        self.eps = float(
            eps
        )

        # --------------------------------------------------------------
        # Region token:
        #
        # t_r = LN(
        #     W_h h*_r
        #     + W_m [a_r,s_r,u_r,rho_r]
        #     + e_r
        # )
        #
        # No projection bias is used because e_r is the explicit
        # anatomical additive term in the frozen formulation.
        # --------------------------------------------------------------

        self.region_state_projection = nn.Linear(
            self.embed_dim,
            self.internal_dim,
            bias=False,
        )

        self.descriptor_projection = nn.Linear(
            self.descriptor_dim,
            self.internal_dim,
            bias=False,
        )

        self.region_embedding = nn.Parameter(
            torch.empty(
                1,
                self.num_regions,
                self.internal_dim,
            )
        )

        self.region_token_norm = nn.LayerNorm(
            self.internal_dim
        )

        # --------------------------------------------------------------
        # One learned query per FER class.
        # --------------------------------------------------------------

        self.class_queries = nn.Parameter(
            torch.empty(
                1,
                self.num_classes,
                self.internal_dim,
            )
        )

        self.query_projection = nn.Linear(
            self.internal_dim,
            self.internal_dim,
            bias=False,
        )

        self.key_projection = nn.Linear(
            self.internal_dim,
            self.internal_dim,
            bias=False,
        )

        self.value_projection = nn.Linear(
            self.internal_dim,
            self.internal_dim,
            bias=False,
        )

        # --------------------------------------------------------------
        # Shared dynamic classifier generator.
        #
        # [c_k, q_k]
        #   -> 256
        #   -> delta_w_k[768] + delta_b_k[1]
        #
        # The final layer is EXACTLY zero initialized.
        # --------------------------------------------------------------

        self.dynamic_generator = nn.Sequential(
            nn.Linear(
                2 * self.internal_dim,
                self.internal_dim,
            ),
            nn.GELU(),
            nn.Linear(
                self.internal_dim,
                self.embed_dim + 1,
            ),
        )

        # --------------------------------------------------------------
        # Training-only regional sufficiency scorer.
        #
        # The SAME scalar scorer is applied to every class context.
        # --------------------------------------------------------------

        self.regional_sufficiency_scorer = nn.Linear(
            self.internal_dim,
            1,
        )

        nn.init.trunc_normal_(
            self.region_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.class_queries,
            std=0.02,
        )

        nn.init.zeros_(
            self.generator_final.weight
        )

        nn.init.zeros_(
            self.generator_final.bias
        )

    @property
    def generator_final(
        self,
    ) -> nn.Linear:
        layer = self.dynamic_generator[-1]

        if not isinstance(
            layer,
            nn.Linear,
        ):
            raise RuntimeError(
                "Unexpected H-CCDC generator-final contract."
            )

        return layer

    def _validate_inputs(
        self,
        *,
        global_embedding: Tensor,
        refined_tokens: Tensor,
        availability: Tensor,
        stability: Tensor,
        usefulness: Tensor,
        reliability: Tensor,
        classifier_weight: Tensor,
        classifier_bias: Optional[Tensor],
    ) -> None:

        if global_embedding.ndim != 2:
            raise ValueError(
                "global_embedding must have shape [B,E]."
            )

        batch_size = int(
            global_embedding.shape[0]
        )

        if tuple(
            global_embedding.shape
        ) != (
            batch_size,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected global_embedding shape."
            )

        if tuple(
            refined_tokens.shape
        ) != (
            batch_size,
            self.num_regions,
            self.embed_dim,
        ):
            raise ValueError(
                "refined_tokens must have shape "
                f"[B,{self.num_regions},{self.embed_dim}]."
            )

        expected_factor_shape = (
            batch_size,
            self.num_regions,
        )

        for name, factor in (
            (
                "availability",
                availability,
            ),
            (
                "stability",
                stability,
            ),
            (
                "usefulness",
                usefulness,
            ),
            (
                "reliability",
                reliability,
            ),
        ):
            if tuple(
                factor.shape
            ) != expected_factor_shape:
                raise ValueError(
                    f"{name} must have shape "
                    f"{expected_factor_shape}."
                )

            if not bool(
                torch.isfinite(
                    factor
                ).all()
            ):
                raise ValueError(
                    f"{name} contains NaN or Inf."
                )

        if tuple(
            classifier_weight.shape
        ) != (
            self.num_classes,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected classifier_weight shape."
            )

        if (
            classifier_bias is not None
            and tuple(
                classifier_bias.shape
            )
            != (
                self.num_classes,
            )
        ):
            raise ValueError(
                "Unexpected classifier_bias shape."
            )

    def relative_dynamic_weight_penalty(
        self,
        *,
        dynamic_weight: Tensor,
        classifier_weight: Tensor,
    ) -> Tensor:
        """Dimensionless relative dynamic-weight regularizer.

        The genuine classifier norm is a detached scale reference.
        The penalty therefore regularizes delta_w only and cannot reduce
        itself by increasing the base POSTER++ classifier norm.
        """

        if dynamic_weight.ndim != 3:
            raise ValueError(
                "dynamic_weight must have shape [B,K,E]."
            )

        if tuple(
            dynamic_weight.shape[1:]
        ) != (
            self.num_classes,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected dynamic_weight shape."
            )

        if tuple(
            classifier_weight.shape
        ) != (
            self.num_classes,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected classifier_weight shape."
            )

        numerator = (
            dynamic_weight
            .square()
            .sum(
                dim=-1
            )
        )

        denominator = (
            classifier_weight
            .detach()
            .square()
            .sum(
                dim=-1
            )
            + self.eps
        )

        return (
            numerator
            / denominator.unsqueeze(0)
        ).mean()

    def forward(
        self,
        *,
        global_embedding: Tensor,
        refined_tokens: Tensor,
        availability: Tensor,
        stability: Tensor,
        usefulness: Tensor,
        reliability: Tensor,
        classifier_weight: Tensor,
        classifier_bias: Optional[Tensor] = None,
    ) -> HCCDCOutput:

        self._validate_inputs(
            global_embedding=global_embedding,
            refined_tokens=refined_tokens,
            availability=availability,
            stability=stability,
            usefulness=usefulness,
            reliability=reliability,
            classifier_weight=classifier_weight,
            classifier_bias=classifier_bias,
        )

        batch_size = int(
            global_embedding.shape[0]
        )

        # Reliability factors remain semantically isolated from direct
        # classification/sufficiency gradients.
        descriptors = torch.stack(
            (
                availability,
                stability,
                usefulness,
                reliability,
            ),
            dim=-1,
        ).detach()

        descriptors = descriptors.to(
            device=refined_tokens.device,
            dtype=refined_tokens.dtype,
        )

        region_tokens = (
            self.region_state_projection(
                refined_tokens
            )
            + self.descriptor_projection(
                descriptors
            )
            + self.region_embedding.to(
                device=refined_tokens.device,
                dtype=refined_tokens.dtype,
            )
        )

        region_tokens = (
            self.region_token_norm(
                region_tokens
            )
        )

        class_queries = (
            self.class_queries.to(
                device=refined_tokens.device,
                dtype=refined_tokens.dtype,
            )
            .expand(
                batch_size,
                -1,
                -1,
            )
        )

        projected_queries = (
            self.query_projection(
                class_queries
            )
        )

        projected_keys = (
            self.key_projection(
                region_tokens
            )
        )

        projected_values = (
            self.value_projection(
                region_tokens
            )
        )

        attention_logits = torch.einsum(
            "bkd,brd->bkr",
            projected_queries,
            projected_keys,
        )

        attention_logits = (
            attention_logits
            / math.sqrt(
                float(
                    self.internal_dim
                )
            )
        )

        attention = torch.softmax(
            attention_logits,
            dim=-1,
        )

        class_contexts = torch.einsum(
            "bkr,brd->bkd",
            attention,
            projected_values,
        )

        generator_input = torch.cat(
            (
                class_contexts,
                class_queries,
            ),
            dim=-1,
        )

        generated = self.dynamic_generator(
            generator_input
        )

        dynamic_weight = generated[
            ...,
            : self.embed_dim
        ]

        dynamic_bias = generated[
            ...,
            self.embed_dim
        ]

        baseline_logits = F.linear(
            global_embedding,
            classifier_weight,
            classifier_bias,
        )

        dynamic_logit_shift = (
            dynamic_weight
            * global_embedding.unsqueeze(1)
        ).sum(
            dim=-1
        ) + dynamic_bias

        logits = (
            baseline_logits
            + dynamic_logit_shift
        )

        regional_sufficiency_logits = (
            self.regional_sufficiency_scorer(
                class_contexts
            )
            .squeeze(-1)
        )

        dynamic_weight_penalty = (
            self.relative_dynamic_weight_penalty(
                dynamic_weight=dynamic_weight,
                classifier_weight=classifier_weight,
            )
        )

        return HCCDCOutput(
            logits=logits,
            baseline_logits=baseline_logits,
            region_tokens=region_tokens,
            attention=attention,
            class_contexts=class_contexts,
            dynamic_weight=dynamic_weight,
            dynamic_bias=dynamic_bias,
            dynamic_logit_shift=(
                dynamic_logit_shift
            ),
            regional_sufficiency_logits=(
                regional_sufficiency_logits
            ),
            dynamic_weight_penalty=(
                dynamic_weight_penalty
            ),
        )
