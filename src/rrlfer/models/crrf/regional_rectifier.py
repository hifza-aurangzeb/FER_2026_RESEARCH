"""Reliability-guided counterfactual regional intervention.

RRL-P v2.4 keeps the CRRF regional reliability semantics intact but replaces
dense logit correction with:

    regional evidence
        -> reliability-weighted mean-margin challenger
        -> counterfactual outcome verification
        -> sparse pairwise intervention

All core inputs are detached inside this module.  Decision-side objectives
therefore train only rectifier parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


OUTCOME_BENEFICIAL = 0
OUTCOME_NEUTRAL = 1
OUTCOME_HARMFUL = 2
NUM_OUTCOMES = 3


@dataclass
class RegionalDecisionRectifierOutput:
    """Structured output of RRL-P v2.4 decision rectification."""

    logits: Tensor

    regional_logits: Tensor
    regional_probabilities: Tensor

    reliability_normalized: Tensor
    reliable_mass: Tensor

    global_class: Tensor
    challenger_class: Tensor

    class_scores: Tensor
    challenger_score: Tensor
    proposal_gap: Tensor

    verifier_features: Tensor
    verifier_logits: Tensor
    verifier_probabilities: Tensor

    predicted_utility: Tensor
    accept_mask: Tensor

    enabled: bool


@dataclass
class RegionalDecisionLossOutput:
    """Decision-side losses, isolated from the RRL-P core."""

    total_loss: Tensor
    regional_loss: Tensor
    proposal_loss: Tensor
    verifier_loss: Tensor

    outcome_target: Tensor

    beneficial_count: int
    neutral_count: int
    harmful_count: int


def reliability_weighted_regional_cross_entropy(
    *,
    regional_logits: Tensor,
    labels: Tensor,
    reliability: Tensor,
    detach_reliability: bool = True,
    eps: float = 1e-8,
) -> Tensor:
    """Reliability-weighted regional CE with stable zero-mass behavior."""

    if regional_logits.ndim != 3:
        raise ValueError(
            "regional_logits must have shape [B, R, K]."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape [B]."
        )

    if reliability.ndim != 2:
        raise ValueError(
            "reliability must have shape [B, R]."
        )

    batch_size, num_regions, num_classes = (
        regional_logits.shape
    )

    if labels.shape[0] != batch_size:
        raise ValueError(
            "Label batch size mismatch."
        )

    if reliability.shape != (
        batch_size,
        num_regions,
    ):
        raise ValueError(
            "Reliability shape mismatch."
        )

    rho = reliability

    if detach_reliability:
        rho = rho.detach()

    rho = rho.clamp(
        min=0.0,
        max=1.0,
    )

    expanded_labels = labels.long().view(
        batch_size,
        1,
    ).expand(
        batch_size,
        num_regions,
    )

    per_region = F.cross_entropy(
        regional_logits.reshape(
            batch_size * num_regions,
            num_classes,
        ),
        expanded_labels.reshape(-1),
        reduction="none",
    ).view(
        batch_size,
        num_regions,
    )

    weighted_sum = (
        rho * per_region
    ).sum()

    mass = rho.sum()

    if float(
        mass.detach()
    ) <= eps:
        return (
            regional_logits.sum()
            * 0.0
        )

    return weighted_sum / (
        mass + eps
    )


def mean_reliable_margin_scores(
    *,
    regional_probabilities: Tensor,
    global_class: Tensor,
    reliability: Tensor,
    eps: float = 1e-8,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
]:
    """Compute the locked v2.3 challenger proposal.

    For global prediction g:

        m[r,k] = p[r,k] - p[r,g]

        S[k] =
            sum_r normalized_rho[r] * m[r,k]

    The current global class is removed from challenger competition.
    """

    if regional_probabilities.ndim != 3:
        raise ValueError(
            "regional_probabilities must have shape [B, R, K]."
        )

    if global_class.ndim != 1:
        raise ValueError(
            "global_class must have shape [B]."
        )

    if reliability.ndim != 2:
        raise ValueError(
            "reliability must have shape [B, R]."
        )

    batch_size, num_regions, num_classes = (
        regional_probabilities.shape
    )

    if global_class.shape[0] != batch_size:
        raise ValueError(
            "global_class batch mismatch."
        )

    if reliability.shape != (
        batch_size,
        num_regions,
    ):
        raise ValueError(
            "reliability shape mismatch."
        )

    rho = reliability.clamp(
        min=0.0,
        max=1.0,
    )

    rho_sum = rho.sum(
        dim=1,
        keepdim=True,
    )

    rho_normalized = (
        rho
        / (
            rho_sum
            + eps
        )
    )

    global_region_probability = (
        regional_probabilities.gather(
            2,
            global_class
            .view(
                batch_size,
                1,
                1,
            )
            .expand(
                batch_size,
                num_regions,
                1,
            ),
        )
        .squeeze(-1)
    )

    regional_margin = (
        regional_probabilities
        - global_region_probability
        .unsqueeze(-1)
    )

    class_scores = (
        rho_normalized
        .unsqueeze(-1)
        * regional_margin
    ).sum(
        dim=1
    )

    global_mask = F.one_hot(
        global_class,
        num_classes=num_classes,
    ).bool()

    class_scores = (
        class_scores.masked_fill(
            global_mask,
            -1.0e4,
        )
    )

    return (
        class_scores,
        rho_normalized,
        regional_margin,
    )


def pairwise_swap_logits(
    *,
    logits: Tensor,
    global_class: Tensor,
    challenger_class: Tensor,
) -> Tensor:
    """Swap only global/challenger logits."""

    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape [B, K]."
        )

    batch_size = logits.shape[0]

    if global_class.shape != (
        batch_size,
    ):
        raise ValueError(
            "global_class shape mismatch."
        )

    if challenger_class.shape != (
        batch_size,
    ):
        raise ValueError(
            "challenger_class shape mismatch."
        )

    global_value = logits.gather(
        1,
        global_class.unsqueeze(1),
    )

    challenger_value = logits.gather(
        1,
        challenger_class.unsqueeze(1),
    )

    swapped = logits.clone()

    swapped.scatter_(
        1,
        global_class.unsqueeze(1),
        challenger_value,
    )

    swapped.scatter_(
        1,
        challenger_class.unsqueeze(1),
        global_value,
    )

    return swapped


def counterfactual_outcome_targets(
    *,
    global_class: Tensor,
    challenger_class: Tensor,
    labels: Tensor,
) -> Tensor:
    """Return B/N/H outcome labels.

    0 = beneficial:
        global wrong, challenger correct

    1 = neutral:
        global wrong, challenger also wrong

    2 = harmful:
        global correct, so challenger would destroy a correct decision
    """

    if (
        global_class.ndim != 1
        or challenger_class.ndim != 1
        or labels.ndim != 1
    ):
        raise ValueError(
            "Outcome inputs must all have shape [B]."
        )

    if not (
        global_class.shape
        == challenger_class.shape
        == labels.shape
    ):
        raise ValueError(
            "Outcome input shapes differ."
        )

    target = torch.full_like(
        labels.long(),
        OUTCOME_NEUTRAL,
    )

    global_correct = (
        global_class == labels
    )

    beneficial = (
        (~global_correct)
        & (
            challenger_class
            == labels
        )
    )

    target[beneficial] = (
        OUTCOME_BENEFICIAL
    )

    target[global_correct] = (
        OUTCOME_HARMFUL
    )

    return target




def counterfactual_outcome_cross_entropy(
    *,
    verifier_logits: Tensor,
    target: Tensor,
) -> Tensor:
    """Batch-present-class-balanced B/N/H verifier CE.

    Raw verifier scores are trained under an approximately uniform
    present-class prior so rare beneficial counterfactual outcomes are
    not overwhelmed by the harmful majority.

    RRL-P v2.4 therefore does NOT interpret the raw verifier softmax as
    deployment posterior probabilities. The empirical training prior is
    reintroduced before the intervention utility is computed.
    """

    if verifier_logits.ndim != 2:
        raise ValueError(
            "verifier_logits must have shape [B, 3]."
        )

    if verifier_logits.shape[1] != NUM_OUTCOMES:
        raise ValueError(
            "Verifier must output exactly three outcome logits."
        )

    if target.shape != (
        verifier_logits.shape[0],
    ):
        raise ValueError(
            "Verifier target shape mismatch."
        )

    target = target.long()

    per_sample = F.cross_entropy(
        verifier_logits,
        target,
        reduction="none",
    )

    class_losses = []

    for outcome in range(NUM_OUTCOMES):
        mask = target == outcome

        if bool(mask.any()):
            class_losses.append(
                per_sample[mask].mean()
            )

    if not class_losses:
        return (
            verifier_logits.sum()
            * 0.0
        )

    return torch.stack(
        class_losses
    ).mean()




def proposal_cross_entropy(
    *,
    class_scores: Tensor,
    global_class: Tensor,
    labels: Tensor,
) -> Tensor:
    """Train proposal ranking only where the protected global path is wrong."""

    wrong = (
        global_class.detach()
        != labels
    )

    if not bool(
        wrong.any()
    ):
        return (
            class_scores.sum()
            * 0.0
        )

    return F.cross_entropy(
        class_scores[wrong],
        labels.long()[wrong],
    )


def regional_decision_loss(
    *,
    output: RegionalDecisionRectifierOutput,
    labels: Tensor,
    reliability: Tensor,
    regional_weight: float = 0.5,
) -> RegionalDecisionLossOutput:
    """Complete v2.4 decision-side objective.

    All inputs from the core have already been detached by the rectifier.
    """

    if regional_weight < 0.0:
        raise ValueError(
            "regional_weight must be non-negative."
        )

    regional_loss = (
        reliability_weighted_regional_cross_entropy(
            regional_logits=(
                output.regional_logits
            ),
            labels=labels,
            reliability=reliability,
            detach_reliability=True,
        )
    )

    proposal_loss = (
        proposal_cross_entropy(
            class_scores=(
                output.class_scores
            ),
            global_class=(
                output.global_class
            ),
            labels=labels,
        )
    )

    outcome_target = (
        counterfactual_outcome_targets(
            global_class=(
                output.global_class
            ),
            challenger_class=(
                output.challenger_class
            ),
            labels=labels,
        )
    )

    verifier_loss = (
        counterfactual_outcome_cross_entropy(
            verifier_logits=(
                output.verifier_logits
            ),
            target=outcome_target,
        )
    )

    total_loss = (
        float(regional_weight)
        * regional_loss
        + proposal_loss
        + verifier_loss
    )

    return RegionalDecisionLossOutput(
        total_loss=total_loss,
        regional_loss=regional_loss,
        proposal_loss=proposal_loss,
        verifier_loss=verifier_loss,
        outcome_target=outcome_target,
        beneficial_count=int(
            (
                outcome_target
                == OUTCOME_BENEFICIAL
            )
            .sum()
            .detach()
            .item()
        ),
        neutral_count=int(
            (
                outcome_target
                == OUTCOME_NEUTRAL
            )
            .sum()
            .detach()
            .item()
        ),
        harmful_count=int(
            (
                outcome_target
                == OUTCOME_HARMFUL
            )
            .sum()
            .detach()
            .item()
        ),
    )


class RegionalDecisionRectifier(
    nn.Module
):
    """RRL-P v2.4 Bayes-corrected sparse counterfactual intervention head."""

    def __init__(
        self,
        *,
        embed_dim: int = 768,
        num_classes: int = 7,
        num_regions: int = 6,
        verifier_hidden_dim: int = 32,

        # Legacy constructor arguments are intentionally retained so current
        # model-factory call sites do not need to change in this transaction.
        compatibility_hidden_dim: int = 16,
        initial_mass_temperature: float = 0.05,
        initial_class_scale: float = 0.5,
        maximum_class_scale: float = 2.0,

        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        del compatibility_hidden_dim
        del initial_mass_temperature
        del initial_class_scale
        del maximum_class_scale

        if embed_dim <= 0:
            raise ValueError(
                "embed_dim must be positive."
            )

        if num_classes <= 1:
            raise ValueError(
                "num_classes must exceed one."
            )

        if num_regions <= 0:
            raise ValueError(
                "num_regions must be positive."
            )

        if verifier_hidden_dim <= 0:
            raise ValueError(
                "verifier_hidden_dim must be positive."
            )

        if eps <= 0.0:
            raise ValueError(
                "eps must be positive."
            )

        self.embed_dim = int(
            embed_dim
        )

        self.num_classes = int(
            num_classes
        )

        self.num_regions = int(
            num_regions
        )

        self.eps = float(
            eps
        )

        # RRL-P v2.4:
        # empirical B/N/H outcome prior estimated ONLY from the
        # optimization/training stream.
        #
        # Persistent state, but NOT a trainable parameter.
        self.register_buffer(
            "outcome_prior",
            torch.full(
                (NUM_OUTCOMES,),
                1.0 / float(NUM_OUTCOMES),
                dtype=torch.float32,
            ),
            persistent=True,
        )

        # One shared regional classifier.
        self.regional_classifier = (
            nn.Linear(
                self.embed_dim,
                self.num_classes,
                bias=True,
            )
        )

        # Region-wise verifier evidence:
        #
        #   a, s, u, rho,
        #   p(region,g),
        #   p(region,k*),
        #   p(region,k*) - p(region,g)
        #
        # => 7 values x R regions.
        #
        # Global/proposal evidence:
        #
        #   p0(g)
        #   p0(k*)
        #   global top1-top2 margin
        #   normalized entropy
        #   absolute reliable mass
        #   challenger score
        #   challenger-vs-runner-up proposal gap
        #
        # => 7 values.
        self.verifier_feature_dim = (
            self.num_regions
            * 7
            + 7
        )

        self.verifier = nn.Sequential(
            nn.Linear(
                self.verifier_feature_dim,
                verifier_hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                verifier_hidden_dim,
                NUM_OUTCOMES,
            ),
        )

        # Exact baseline-preserving initialization:
        #
        # P(B) == P(H), therefore predicted utility == 0
        # and the strict >0 intervention rule rejects every proposal.
        nn.init.zeros_(
            self.verifier[-1].weight
        )

        nn.init.zeros_(
            self.verifier[-1].bias
        )


    @torch.no_grad()
    def set_outcome_prior(
        self,
        prior: Tensor,
    ) -> Tensor:
        """Set the normalized deployment B/N/H prior."""

        prior = torch.as_tensor(
            prior,
            device=self.outcome_prior.device,
            dtype=self.outcome_prior.dtype,
        ).detach()

        if prior.shape != (
            NUM_OUTCOMES,
        ):
            raise ValueError(
                "Outcome prior must have shape [3]."
            )

        if not bool(
            torch.isfinite(prior).all()
        ):
            raise ValueError(
                "Outcome prior contains NaN or Inf."
            )

        if bool(
            (prior < 0.0).any()
        ):
            raise ValueError(
                "Outcome prior may not be negative."
            )

        if float(
            prior.sum().item()
        ) <= 0.0:
            raise ValueError(
                "Outcome prior requires positive total mass."
            )

        prior = prior.clamp_min(
            self.eps
        )

        prior = (
            prior
            / prior.sum()
        )

        self.outcome_prior.copy_(
            prior
        )

        return (
            self.outcome_prior
            .detach()
            .clone()
        )

    @torch.no_grad()
    def set_outcome_prior_from_counts(
        self,
        counts: Tensor,
    ) -> Tensor:
        """Estimate the prior from training B/N/H counts."""

        counts = torch.as_tensor(
            counts,
            device=self.outcome_prior.device,
            dtype=self.outcome_prior.dtype,
        ).detach()

        if counts.shape != (
            NUM_OUTCOMES,
        ):
            raise ValueError(
                "Outcome counts must have shape [3]."
            )

        return self.set_outcome_prior(
            counts
        )

    def initialize_regional_classifier(
        self,
        *,
        weight: Tensor,
        bias: Optional[Tensor],
    ) -> None:
        """Initialize regional class geometry from POSTER++."""

        expected_weight = (
            self.num_classes,
            self.embed_dim,
        )

        if tuple(
            weight.shape
        ) != expected_weight:
            raise ValueError(
                "Unexpected classifier weight shape: "
                f"{tuple(weight.shape)} versus "
                f"{expected_weight}."
            )

        if (
            bias is not None
            and tuple(
                bias.shape
            )
            != (
                self.num_classes,
            )
        ):
            raise ValueError(
                "Unexpected classifier bias shape."
            )

        with torch.no_grad():
            self.regional_classifier.weight.copy_(
                weight.detach()
            )

            if bias is None:
                self.regional_classifier.bias.zero_()
            else:
                self.regional_classifier.bias.copy_(
                    bias.detach()
                )

    def _factor_or_default(
        self,
        factor: Optional[Tensor],
        *,
        reliability: Tensor,
        default: str,
    ) -> Tensor:

        if factor is not None:
            if factor.shape != (
                reliability.shape
            ):
                raise ValueError(
                    "Reliability-factor shape mismatch."
                )

            return (
                factor.detach()
                .clamp(
                    min=0.0,
                    max=1.0,
                )
            )

        if default == "one":
            return torch.ones_like(
                reliability
            )

        if default == "reliability":
            return (
                reliability
                .detach()
                .clamp(
                    min=0.0,
                    max=1.0,
                )
            )

        raise RuntimeError(
            "Unknown default factor mode."
        )

    def forward(
        self,
        *,
        global_logits: Tensor,
        refined_tokens: Tensor,
        reliability: Tensor,
        availability: Optional[
            Tensor
        ] = None,
        stability: Optional[
            Tensor
        ] = None,
        usefulness: Optional[
            Tensor
        ] = None,
        enabled: bool = True,
        detach_reliability: bool = True,
    ) -> RegionalDecisionRectifierOutput:

        del detach_reliability

        if global_logits.ndim != 2:
            raise ValueError(
                "global_logits must have shape [B, K]."
            )

        if refined_tokens.ndim != 3:
            raise ValueError(
                "refined_tokens must have shape [B, R, E]."
            )

        if reliability.ndim != 2:
            raise ValueError(
                "reliability must have shape [B, R]."
            )

        batch_size = (
            global_logits.shape[0]
        )

        if global_logits.shape != (
            batch_size,
            self.num_classes,
        ):
            raise ValueError(
                "Unexpected global_logits shape."
            )

        if refined_tokens.shape != (
            batch_size,
            self.num_regions,
            self.embed_dim,
        ):
            raise ValueError(
                "Unexpected refined_tokens shape."
            )

        if reliability.shape != (
            batch_size,
            self.num_regions,
        ):
            raise ValueError(
                "Unexpected reliability shape."
            )

        # ------------------------------------------------------------------
        # Core/decision isolation.
        # ------------------------------------------------------------------

        z0 = global_logits.detach()

        decision_tokens = (
            refined_tokens.detach()
        )

        rho = (
            reliability.detach()
            .clamp(
                min=0.0,
                max=1.0,
            )
        )

        a = self._factor_or_default(
            availability,
            reliability=rho,
            default="one",
        )

        s = self._factor_or_default(
            stability,
            reliability=rho,
            default="one",
        )

        u = self._factor_or_default(
            usefulness,
            reliability=rho,
            default="reliability",
        )

        regional_logits = (
            self.regional_classifier(
                decision_tokens
            )
        )

        regional_probabilities = (
            torch.softmax(
                regional_logits,
                dim=-1,
            )
        )

        global_probabilities = (
            torch.softmax(
                z0,
                dim=-1,
            )
        )

        global_class = (
            global_probabilities
            .argmax(
                dim=-1
            )
        )

        (
            class_scores,
            rho_normalized,
            regional_margin,
        ) = mean_reliable_margin_scores(
            regional_probabilities=(
                regional_probabilities
            ),
            global_class=global_class,
            reliability=rho,
            eps=self.eps,
        )

        ranked = class_scores.topk(
            k=min(
                2,
                self.num_classes,
            ),
            dim=-1,
        )

        challenger_class = (
            ranked.indices[:, 0]
        )

        challenger_score = (
            ranked.values[:, 0]
        )

        if self.num_classes > 2:
            proposal_gap = (
                ranked.values[:, 0]
                - ranked.values[:, 1]
            )
        else:
            proposal_gap = (
                challenger_score
                .new_zeros(
                    challenger_score.shape
                )
            )

        # ------------------------------------------------------------------
        # Region-wise pairwise evidence.
        #
        # Verifier inputs are detached so verifier supervision cannot reshape
        # the regional classifier.  Regional/proposal losses have independent
        # responsibility for that classifier.
        # ------------------------------------------------------------------

        pr_verify = (
            regional_probabilities
            .detach()
        )

        class_score_verify = (
            class_scores.detach()
        )

        challenger_verify = (
            challenger_class.detach()
        )

        global_verify = (
            global_class.detach()
        )

        p_region_global = (
            pr_verify.gather(
                2,
                global_verify
                .view(
                    batch_size,
                    1,
                    1,
                )
                .expand(
                    batch_size,
                    self.num_regions,
                    1,
                ),
            )
            .squeeze(-1)
        )

        p_region_challenger = (
            pr_verify.gather(
                2,
                challenger_verify
                .view(
                    batch_size,
                    1,
                    1,
                )
                .expand(
                    batch_size,
                    self.num_regions,
                    1,
                ),
            )
            .squeeze(-1)
        )

        pairwise_margin = (
            p_region_challenger
            - p_region_global
        )

        region_features = torch.stack(
            [
                a,
                s,
                u,
                rho,
                p_region_global,
                p_region_challenger,
                pairwise_margin,
            ],
            dim=-1,
        ).reshape(
            batch_size,
            self.num_regions * 7,
        )

        p0 = (
            global_probabilities
            .detach()
        )

        p0_global = (
            p0.gather(
                1,
                global_verify.unsqueeze(1),
            )
            .squeeze(1)
        )

        p0_challenger = (
            p0.gather(
                1,
                challenger_verify.unsqueeze(1),
            )
            .squeeze(1)
        )

        top_global = p0.topk(
            k=2,
            dim=-1,
        ).values

        global_margin = (
            top_global[:, 0]
            - top_global[:, 1]
        )

        normalized_entropy = (
            -(
                p0
                * torch.log(
                    p0.clamp_min(
                        self.eps
                    )
                )
            ).sum(
                dim=-1
            )
            / math.log(
                self.num_classes
            )
        )

        reliable_mass = (
            rho.mean(
                dim=1,
                keepdim=True,
            )
        )

        global_features = torch.stack(
            [
                p0_global,
                p0_challenger,
                global_margin,
                normalized_entropy,
                reliable_mass.squeeze(1),
                challenger_score.detach(),
                proposal_gap.detach(),
            ],
            dim=1,
        )

        verifier_features = torch.cat(
            [
                region_features,
                global_features,
            ],
            dim=1,
        ).detach()

        if verifier_features.shape[1] != (
            self.verifier_feature_dim
        ):
            raise RuntimeError(
                "Unexpected verifier feature count."
            )

        verifier_logits = (
            self.verifier(
                verifier_features
            )
        )

        # Balanced-training scores are converted back to the
        # empirical training distribution before decision making:
        #
        #   corrected_v[c] = raw_v[c] + log(pi_train[c])
        #
        # No validation-derived prior and no tuned threshold.
        log_outcome_prior = torch.log(
            self.outcome_prior
            .to(
                device=verifier_logits.device,
                dtype=verifier_logits.dtype,
            )
            .clamp_min(
                self.eps
            )
        )

        corrected_verifier_logits = (
            verifier_logits
            + log_outcome_prior.unsqueeze(0)
        )

        verifier_probabilities = (
            torch.softmax(
                corrected_verifier_logits,
                dim=-1,
            )
        )

        predicted_utility = (
            verifier_probabilities[
                :,
                OUTCOME_BENEFICIAL
            ]
            - verifier_probabilities[
                :,
                OUTCOME_HARMFUL
            ]
        )

        has_reliable_evidence = (
            rho.sum(
                dim=1
            )
            > self.eps
        )

        accept_mask = (
            has_reliable_evidence
            & (
                predicted_utility
                > 0.0
            )
        )

        if not enabled:
            accept_mask = torch.zeros_like(
                accept_mask
            )

        swapped_logits = (
            pairwise_swap_logits(
                logits=z0,
                global_class=global_class,
                challenger_class=(
                    challenger_class
                ),
            )
        )

        active_logits = torch.where(
            accept_mask.unsqueeze(1),
            swapped_logits,
            z0,
        )

        # Disabled mode preserves the original tensor/gradient contract.
        logits = (
            active_logits
            if enabled
            else global_logits
        )

        return RegionalDecisionRectifierOutput(
            logits=logits,
            regional_logits=regional_logits,
            regional_probabilities=(
                regional_probabilities
            ),
            reliability_normalized=(
                rho_normalized
            ),
            reliable_mass=reliable_mass,
            global_class=global_class,
            challenger_class=(
                challenger_class
            ),
            class_scores=class_scores,
            challenger_score=(
                challenger_score
            ),
            proposal_gap=proposal_gap,
            verifier_features=(
                verifier_features
            ),
            verifier_logits=(
                verifier_logits
            ),
            verifier_probabilities=(
                verifier_probabilities
            ),
            predicted_utility=(
                predicted_utility
            ),
            accept_mask=accept_mask,
            enabled=bool(enabled),
        )
