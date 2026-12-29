"""Frozen numerical settings and orthogonal module switches.

Default values use the validated 1500-step budget ramp. Profile names are
experimental controls, not claims of observed independent module gains.
"""

import copy

M1_RAMP_STEPS = 1500

BASE_SETTINGS = dict(
    seed=0,
    total_steps=10000,
    mask_steps=6000,
    recovery_steps=4000,
    target_count=496180,
    target_bytes=123054171,
    lambda_mask=0.15,
    mask_lr=0.01,
    mask_logits=[10.0, 1.0],
    mask_loss="0.8*L1 +0.2*(1-SSIM +0.15*mean(hard_mask)^2)",
    mask_scheduler=dict(
        gamma=0.95, step_size=400, order="after xyz update and before optimizer update"
    ),
    mask_position_lr_max_steps=36000,
    mask_opacity_lr=0.05,
    export="topK(keep_logit-drop_logit), descending; sourceID ascending for ties; retain source order",
    recovery_loss="0.8*L1+0.2*(1-SSIM)",
    recovery_geometry="first500 hard recovery steps frozen, then1.0x",
    recovery_optimizer="fresh Adam eps1e-15, no weight decay; 3DGS attribute rates",
    total_compute_scope="6000 masked updates +4000 compact updates; smoke/compile/evaluation separately timed",
    densification=False,
    opacity_reset=False,
    exposure=False,
    protocol="MaskGaussian fixed-budget local adaptation; not official reference reproduction",
)

CONTROL = dict(
    ramp_steps=M1_RAMP_STEPS,
    mask_steps=6000,
    start_fraction=1.0,
    schedule="half cosine; hold after ramp",
    rho=2.0,
    dual_initial=0.0,
    dual_rate=1.0,
    dual_interval=50,
    dual_clip=5.0,
    weight=0.2,
    equality_constraint="mean softmax keep probability - target fraction",
    objective="0.8*L1+0.2*(1-SSIM)+0.2*(dual*d+0.5*rho*d*d)",
    dual_update="clip(dual+dual_rate*detach(d),-dual_clip,dual_clip), every50 updates",
    target_at_end="actual target_count / original Gaussian count",
    tolerance=0.02,
    changes="replace old .2*.15*mean(sampled_mask)^2 only; no gate/optimizer/RNG changes",
)

SAMPLER = dict(
    start_iteration=4501,
    last_iteration=6000,
    mode="deterministic exact-K forward",
    ranking="float64 keep-minus-drop logit; source-ID ascending for ties",
    backward="native hard-Gumbel gate straight-through surrogate; biased, not exact TopK derivative",
    rng="consume exactly one native Gumbel gate draw as in reference, no additional random sampling",
    selection_can_change=True,
    permanent_deletion_during_learning=False,
)

PROGRESSIVE_SETTINGS = copy.deepcopy(BASE_SETTINGS)
PROGRESSIVE_SETTINGS.update(
    lambda_mask=None,
    budget_control=copy.deepcopy(CONTROL),
    mask_loss=CONTROL["objective"],
    protocol="MaskGaussian progressive expected-cardinality constraint; local adaptation, not official reproduction",
)
DEFAULT_SETTINGS = copy.deepcopy(PROGRESSIVE_SETTINGS)
DEFAULT_SETTINGS.update(
    exact_k_sampler=copy.deepcopy(SAMPLER),
    protocol="MaskGaussian progressive budget plus late exact-K forward; local adaptation, not official reproduction",
)
PROFILES = {
    "native_mask": dict(budget=False, exact_selection=False),
    "budget_only": dict(budget=True, exact_selection=False),
    "exact_only": dict(budget=False, exact_selection=True),
    "full": dict(budget=True, exact_selection=True),
}


def settings_for_count(n, profile="full", retained_fraction="0.1"):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("Positive original Gaussian count required")
    if profile not in PROFILES:
        raise ValueError("Unknown module profile: " + str(profile))
    switches = PROFILES[profile]
    result = copy.deepcopy(PROGRESSIVE_SETTINGS if switches["budget"] else BASE_SETTINGS)
    if switches["exact_selection"]:
        result["exact_k_sampler"] = copy.deepcopy(SAMPLER)
        result["protocol"] = (
            DEFAULT_SETTINGS["protocol"]
            if switches["budget"]
            else "Native mask objective plus local late exact-K forward adaptation"
        )
    from pbesgs.retention import target_count

    result["target_count"] = target_count(n, retained_fraction)
    result["target_bytes"] = result["target_count"] * 248 + 1525 + len(str(result["target_count"]))
    return result
