"""Gemma 4's vision tower for the Neuron backend: the image's patches to its soft tokens in the
text model's embedding space, as transformers' Gemma4Model.get_image_features computes them
(Gemma4VisionModel, then embed_vision), in the checkpoint's dtype.

The encoder runs as three compiled graphs with the weights passed as inputs: the patch embedding,
one encoder layer (called once per layer), and the pooling with the projection into the text
model. Gemma 4's image processor pads every image to the same number of patches (max_soft_tokens
x pooling_kernel_size^2, 2,520 for 280 soft tokens), so the graphs have one shape. What depends
only on the patch positions (the rotary tables, the padding mask, the pooling matrix) is computed
on the host, with transformers' own code where it has one.

Every rank of a copy holds its share of each encoder layer (heads and MLP columns) and the
whole patch embedding and pooling; neuron_model.splice puts the soft tokens into the state.
When the heads (or the MLP columns) don't divide the ranks, they split over g = gcd(heads, ranks)
groups of ranks instead: each group holds 1/g of them, the ranks of a group compute the same
partial sums, and the row-parallel weights are scaled by g / ranks so that the all-reduce still
sums to one tower's output (a power of two, exact, when the ranks are). E2B's and E4B's 12 heads
over 8 ranks: 4 groups of 3 heads. g = 1 is the whole tower on every rank.

Clipped linears (Gemma4ClippableLinear, `use_clipped_linears`: E2B, E4B) clamp each linear's input
and output to the checkpoint's scalar bounds; a row-parallel linear's output is clamped after the
all-reduce, on the whole sum.

The 12B (Gemma4Unified) has no tower: `unified_embed` runs its encoder-free embedder (LayerNorm,
dense, LayerNorm, factorized position embedding, LayerNorm, then the projection's RMSNorm and
linear) as one graph, whole on every rank.
"""

from __future__ import annotations

import math
from typing import Any

PREFIX = "model."
TOWER_WEIGHT = PREFIX + "vision_tower.patch_embedder.input_proj.weight"
# One of a clipped tower's bounds (load_vision reads every linear's four of every layer).
CLIP_WEIGHT = PREFIX + "vision_tower.encoder.layers.0.self_attn.q_proj.input_min"
UNIFIED_WEIGHT = PREFIX + "vision_embedder.patch_dense.weight"
# A clipped layer's bounds per linear: input min, input max, output min, output max.
CLIP_NAMES = ("c_q", "c_k", "c_v", "c_o", "c_gate", "c_up", "c_down")
LAYER_NAMES = (
    "ln_in",
    "w_q",
    "w_k",
    "w_v",
    "w_o",
    "q_norm",
    "k_norm",
    "ln_post_attn",
    "ln_pre_ff",
    "w_gate",
    "w_up",
    "w_down",
    "ln_post_ff",
)


def _rms(x: Any, w: Any | None, eps: float) -> Any:
    """Gemma4RMSNorm: float32, times the weight when it has one, back to x's dtype."""
    import torch

    xf = x.float()
    y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def _rotate_half(x: Any) -> Any:
    import torch

    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rope2d(x: Any, cos: Any, sin: Any) -> Any:
    """apply_multidimensional_rope over two axes: x [L, heads, hd], cos and sin [L, hd]; each
    half of the head dim rotates with its own axis's angles."""
    import torch

    half = x.shape[-1] // 2
    parts = []
    for k in range(2):
        xs = x[..., k * half : (k + 1) * half]
        c = cos[:, None, k * half : (k + 1) * half]
        s = sin[:, None, k * half : (k + 1) * half]
        parts.append(xs * c + _rotate_half(xs) * s)
    return torch.cat(parts, dim=-1)


def vision_patch(px: Any, pos_emb_xy: Any, pad: Any, w_in: Any, table: Any) -> Any:
    """Gemma4VisionPatchEmbedder: px [L, 3 p^2] float32 in [0, 1], pos_emb_xy [L, 2] int64
    (clamped at 0), pad [L] bool. Returns [L, hidden] in the weights' dtype."""
    import torch

    x = (2 * (px - 0.5)).to(w_in.dtype)
    h = torch.matmul(x, w_in)
    pe = torch.index_select(table[0], 0, pos_emb_xy[:, 0]) + torch.index_select(
        table[1], 0, pos_emb_xy[:, 1]
    )
    pe = torch.where(pad[:, None], torch.zeros((), dtype=pe.dtype, device=pe.device), pe)
    return h + pe


def vision_layer(
    h: Any,
    cos: Any,
    sin: Any,
    bias: Any,
    ln_in: Any,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_o: Any,
    q_norm: Any,
    k_norm: Any,
    ln_post_attn: Any,
    ln_pre_ff: Any,
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    ln_post_ff: Any,
    *clips: Any,
    heads: int,
    eps: float,
    q_chunk: int = 0,
    reduce: Any = None,
) -> Any:
    """Gemma4VisionEncoderLayer on h [L, hidden]: bidirectional attention over the image's
    patches (bias [L] float32: 0 for a patch, a large negative for padding), scaling 1.0,
    probabilities in float32 cast to the values' dtype; then the gated GELU(tanh) MLP. Under
    tensor parallelism the rank holds `heads` of the heads and its share of the MLP's columns,
    and `reduce` (an all-reduce) sums the row-parallel o_proj and down_proj outputs. With clipped
    linears, `clips` holds each linear's bounds [4] (CLIP_NAMES)."""
    import torch

    bounds = dict(zip(CLIP_NAMES, clips, strict=True)) if clips else {}

    def cin(x: Any, name: str) -> Any:
        return torch.clamp(x, bounds[name][0], bounds[name][1]) if bounds else x

    def cout(x: Any, name: str) -> Any:
        return torch.clamp(x, bounds[name][2], bounds[name][3]) if bounds else x

    def lin(x: Any, w: Any, name: str) -> Any:  # a column-parallel linear: clamped whole here
        return cout(torch.matmul(cin(x, name), w), name)

    t = h.shape[0]
    x = _rms(h, ln_in, eps)
    q = lin(x, w_q, "c_q").reshape(t, heads, -1)
    k = lin(x, w_k, "c_k").reshape(t, heads, -1)
    v = lin(x, w_v, "c_v").reshape(t, heads, -1)
    q = _rope2d(_rms(q, q_norm, eps), cos, sin).permute(1, 0, 2)
    k = _rope2d(_rms(k, k_norm, eps), cos, sin).permute(1, 0, 2)
    v = _rms(v, None, eps).permute(1, 0, 2)
    chunk = q_chunk if q_chunk and q_chunk < t else t
    outs = []
    for c in range(0, t, chunk):
        s = torch.matmul(q[:, c : c + chunk], k.transpose(-1, -2)).float() + bias[None, None, :]
        p = torch.softmax(s, dim=-1).to(v.dtype)
        outs.append(torch.matmul(p, v))
    a = torch.cat(outs, dim=1).permute(1, 0, 2).reshape(t, -1)
    o = torch.matmul(cin(a, "c_o"), w_o)  # row-parallel: its output clamped after the sum
    o = cout(o if reduce is None else reduce(o), "c_o")
    h = h + _rms(o, ln_post_attn, eps)
    x = _rms(h, ln_pre_ff, eps)
    m = torch.nn.functional.gelu(lin(x, w_gate, "c_gate"), approximate="tanh") * lin(
        x, w_up, "c_up"
    )
    d = torch.matmul(cin(m, "c_down"), w_down)
    d = cout(d if reduce is None else reduce(d), "c_down")
    return h + _rms(d, ln_post_ff, eps)


def _layer_norm(x: Any, w: Any, b: Any, eps: float) -> Any:
    """nn.LayerNorm in float32 (as torch computes it for bf16), back to x's dtype."""
    import torch

    y = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps)
    return y.to(x.dtype)


def unified_embed(
    px: Any,
    pos: Any,
    valid: Any,
    ln1_w: Any,
    ln1_b: Any,
    w_dense: Any,
    b_dense: Any,
    ln2_w: Any,
    ln2_b: Any,
    pos_table: Any,
    lnp_w: Any,
    lnp_b: Any,
    w_proj: Any,
    *,
    eps: float,
    ln_eps: float = 1e-5,
) -> Any:
    """Gemma4UnifiedVisionEmbedder then the projection (Gemma4UnifiedMultimodalEmbedder), on one
    image's merged patches px [N, k^2 p^2 3] float32 in [0, 1]: LayerNorm, dense (with bias),
    LayerNorm, plus the factorized position embedding (pos [N, 2] int64 clamped at 0, valid [N]:
    1 for a patch, 0 for padding), LayerNorm, the unweighted RMSNorm and the projection. Returns
    [N, text hidden]; rows past the image's patch count are padding."""
    import torch

    x = px.to(w_dense.dtype)
    x = _layer_norm(x, ln1_w, ln1_b, ln_eps)
    x = torch.matmul(x, w_dense) + b_dense
    x = _layer_norm(x, ln2_w, ln2_b, ln_eps)
    pe = torch.index_select(pos_table[:, 0], 0, pos[:, 0]) + torch.index_select(
        pos_table[:, 1], 0, pos[:, 1]
    )
    x = x + pe * valid[:, None].to(pe.dtype)
    x = _layer_norm(x, lnp_w, lnp_b, ln_eps)
    return torch.matmul(_rms(x, None, eps), w_proj)


def vision_pool(
    h: Any,
    pad: Any,
    pool: Any,
    std_bias: Any,
    std_scale: Any,
    w_proj: Any,
    *,
    root: float,
    eps: float,
) -> Any:
    """Gemma4VisionPooler, the standardization and embed_vision: padding patches zeroed, the
    k x k average (pool [soft tokens, L] float32, the host's one-hot / k^2) in float32 cast back,
    times sqrt(hidden) in float32, standardized, cast to the weights' dtype; then the projection's
    unweighted RMSNorm and linear. Returns [soft tokens, text hidden]; rows past the image's
    soft-token count are padding."""
    import torch

    h = torch.where(pad[:, None], torch.zeros((), dtype=h.dtype, device=h.device), h)
    o = torch.matmul(pool, h.float()).to(h.dtype)
    o = (o.float() * root - std_bias.float()) * std_scale.float()
    o = o.to(w_proj.dtype)
    return torch.matmul(_rms(o, None, eps), w_proj)


class VisionTables:
    """The host-side inputs that depend only on the patch positions, from transformers' own
    rotary embedding for the cos and sin."""

    def __init__(self, vision_config: Any, dtype: Any):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionRotaryEmbedding

        self.rot = Gemma4VisionRotaryEmbedding(vision_config)
        self.k = int(vision_config.pooling_kernel_size)
        self.dtype = dtype

    def __call__(self, positions: Any, soft_tokens: int) -> dict[str, Any]:
        """positions [L, 2] int64 (x, y; (-1, -1) for padding) -> cos, sin [L, hd] (dtype),
        pad [L] bool, bias [L] float32, clamped positions [L, 2] int64, pool [soft, L] float32."""
        import torch

        pos = torch.as_tensor(positions, dtype=torch.long)
        pad = (pos == -1).all(dim=-1)
        dummy = torch.zeros(1, dtype=self.dtype)
        cos, sin = self.rot(dummy, pos[None])
        clamped = pos.clamp(min=0)
        # Gemma4VisionPooler._avg_pool_by_positions, operation for operation.
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kidx = torch.div(clamped, self.k, rounding_mode="floor")
        kidx = kidx[..., 0] + (max_x // self.k) * kidx[..., 1]
        pool = torch.nn.functional.one_hot(kidx.long(), soft_tokens).float() / (self.k**2)
        neg = torch.finfo(torch.float32).min
        return {
            "cos": cos[0].to(self.dtype).contiguous(),
            "sin": sin[0].to(self.dtype).contiguous(),
            "pad": pad,
            "bias": torch.where(pad, torch.tensor(neg), torch.tensor(0.0)).float(),
            "pos": clamped,
            "pool": pool.t().contiguous(),
        }


def _weight_names(path: str) -> set[str] | None:
    """The checkpoint's tensor names, from its index or (a one-file checkpoint, the 12B) from
    model.safetensors' header; None when neither can be read."""
    import json
    import os

    index = os.path.join(path, "model.safetensors.index.json")
    try:
        if os.path.exists(index):
            with open(index) as f:
                return set(json.load(f)["weight_map"])
        from safetensors import safe_open

        with safe_open(os.path.join(path, "model.safetensors"), framework="pt") as f:
            return set(f.keys())
    except (OSError, KeyError, ValueError):
        return None


def is_unified(vision_config: Any) -> bool:
    return getattr(vision_config, "model_type", "") == "gemma4_unified_vision"


def vision_problem(path: str) -> str | None:
    """Why the checkpoint at `path` can't run its vision tower, or None when it can. Decided once
    on the host, before any rank starts, from what the ranks would load: decision_config.json
    must take images, the config must have a vision tower (Gemma 4's, or the 12B's encoder-free
    embedder) and the weights its tensors (with clipped linears, their bounds too). Any number of
    ranks works: a tower whose heads or MLP columns don't divide them splits over fewer groups
    (load_vision), so the ranks don't enter into it."""
    import transformers

    from ..core import DecisionConfig
    from ..core.config import IMAGE

    if IMAGE not in DecisionConfig.load(path).inputs:
        return "its decision_config.json takes no images"
    vc = getattr(transformers.AutoConfig.from_pretrained(path), "vision_config", None)
    if vc is None:
        return "it has no vision tower"
    names = _weight_names(path)
    if names is None:
        return "its weight names can't be read"
    if (UNIFIED_WEIGHT if is_unified(vc) else TOWER_WEIGHT) not in names:
        return "its weights have no vision tower"
    if not is_unified(vc) and getattr(vc, "model_type", "gemma4_vision") != "gemma4_vision":
        return f"its vision tower ({vc.model_type}) isn't one the Neuron backend runs"
    if getattr(vc, "use_clipped_linears", False) and CLIP_WEIGHT not in names:
        return "its vision tower has clipped linears, but its weights have no clip bounds"
    return None


def split_groups(n: int, world: int) -> int:
    """The groups `n` heads (or MLP columns) split over across `world` ranks: gcd(n, world)."""
    return math.gcd(n, world)


def load_vision(
    get: Any, vision_config: Any, dtype: Any, dev: Any, world: int = 1, rank: int = 0
) -> dict[str, Any]:
    """The tower's weights from `get(name)` (full checkpoint names), linears stored [in, out].
    Each encoder layer is split over `world` ranks: this rank's heads of q, k, v (columns) and
    o_proj (rows), and its columns of gate/up and rows of down_proj."""

    def lin(name: str) -> Any:
        return get(name).t()

    if is_unified(vision_config):
        return _load_unified(get, dtype, dev)
    heads, hd = int(vision_config.num_attention_heads), int(vision_config.head_dim)
    inter = int(vision_config.intermediate_size)
    # Heads and MLP columns over gcd(n, world) groups of ranks (rank r in group r % g); the
    # row-parallel weights scaled by g / world, so the all-reduce of the group's duplicates sums
    # to one tower's output.
    gh, gm = split_groups(heads, world), split_groups(inter, world)
    hl, il = heads // gh * hd, inter // gm
    a0, m0 = (rank % gh) * hl, (rank % gm) * il
    so, sd = gh / world, gm / world

    def cols(name: str, lo: int, n: int) -> Any:
        return lin(name)[:, lo : lo + n]

    def rows(name: str, lo: int, n: int) -> Any:
        return lin(name)[lo : lo + n]

    import torch

    p = PREFIX + "vision_tower."
    w: dict[str, Any] = {
        "w_in": lin(p + "patch_embedder.input_proj.weight"),
        "table": get(p + "patch_embedder.position_embedding_table"),
        "w_proj": lin(PREFIX + "embed_vision.embedding_projection.weight"),
    }
    layers = []
    for i in range(int(vision_config.num_hidden_layers)):
        q = f"{p}encoder.layers.{i}."
        layers.append(
            {
                "ln_in": get(q + "input_layernorm.weight"),
                "w_q": cols(q + "self_attn.q_proj.linear.weight", a0, hl),
                "w_k": cols(q + "self_attn.k_proj.linear.weight", a0, hl),
                "w_v": cols(q + "self_attn.v_proj.linear.weight", a0, hl),
                "w_o": rows(q + "self_attn.o_proj.linear.weight", a0, hl) * so,
                "q_norm": get(q + "self_attn.q_norm.weight"),
                "k_norm": get(q + "self_attn.k_norm.weight"),
                "ln_post_attn": get(q + "post_attention_layernorm.weight"),
                "ln_pre_ff": get(q + "pre_feedforward_layernorm.weight"),
                "w_gate": cols(q + "mlp.gate_proj.linear.weight", m0, il),
                "w_up": cols(q + "mlp.up_proj.linear.weight", m0, il),
                "w_down": rows(q + "mlp.down_proj.linear.weight", m0, il) * sd,
                "ln_post_ff": get(q + "post_feedforward_layernorm.weight"),
            }
        )
        if getattr(vision_config, "use_clipped_linears", False):
            for c, mod in zip(CLIP_NAMES, _CLIPPED, strict=True):
                b = q + mod + "."
                layers[-1][c] = torch.stack(
                    [
                        get(b + x).reshape(())
                        for x in ("input_min", "input_max", "output_min", "output_max")
                    ]
                )
    if getattr(vision_config, "standardize", False):
        w["std_bias"], w["std_scale"] = get(p + "std_bias"), get(p + "std_scale")
    else:  # no standardization: the identity
        w["std_bias"] = torch.zeros(w["w_proj"].shape[0])
        w["std_scale"] = torch.ones(w["w_proj"].shape[0])
    w["heads"] = heads // gh  # this rank's heads (an int, not a tensor)
    # In the model's dtype, as transformers loads the buffers (it reads them back with .float()).
    out = {k: v if isinstance(v, int) else v.to(dtype).contiguous().to(dev) for k, v in w.items()}
    # The clip bounds too (the checkpoint stores them in bf16, as transformers loads them).
    out["layers"] = [{k: v.to(dtype).contiguous().to(dev) for k, v in lw.items()} for lw in layers]
    out["kind"] = "tower"
    return out


_CLIPPED = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
UNIFIED_NAMES = (
    "ln1_w",
    "ln1_b",
    "w_dense",
    "b_dense",
    "ln2_w",
    "ln2_b",
    "pos_table",
    "lnp_w",
    "lnp_b",
    "w_proj",
)


def _load_unified(get: Any, dtype: Any, dev: Any) -> dict[str, Any]:
    """The 12B's encoder-free embedder, whole on every rank (41 M parameters)."""
    p = PREFIX + "vision_embedder."
    w = {
        "ln1_w": get(p + "patch_ln1.weight"),
        "ln1_b": get(p + "patch_ln1.bias"),
        "w_dense": get(p + "patch_dense.weight").t(),
        "b_dense": get(p + "patch_dense.bias"),
        "ln2_w": get(p + "patch_ln2.weight"),
        "ln2_b": get(p + "patch_ln2.bias"),
        "pos_table": get(p + "pos_embedding"),  # [posemb, 2, D]
        "lnp_w": get(p + "pos_norm.weight"),
        "lnp_b": get(p + "pos_norm.bias"),
        "w_proj": get(PREFIX + "embed_vision.embedding_projection.weight").t(),
    }
    out: dict[str, Any] = {k: v.to(dtype).contiguous().to(dev) for k, v in w.items()}
    out["kind"] = "unified"
    return out
