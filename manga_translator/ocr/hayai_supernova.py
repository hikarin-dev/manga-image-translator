'''
Self-contained torch port of Hayai OCR v2.7 "Supernova"
(https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova, Apache-2.0,
revision b00317ed69fccee5f787187d913fcf8a96f37f65, pinned in model_hayai.py).

The upstream remote code imports `Siglip2VisionModel` from transformers >= 4.49;
this venv pins transformers 4.46.3 (manga-ocr breaks on 5.x). So:
  - the image processor is upstream `processing_hayai.py` (HayaiImageProcessor:
    per-crop "auto" patch budget, Pillow bilinear resize, [-1, 1] in fp16);
  - the SigLIP2 NaFlex vision tower is re-implemented in plain torch with the
    upstream parameter names (checkpoint loads unchanged), ported from
    transformers 5.17; it also hands every layer's input to depth fusion;
  - the decoder is upstream `modeling_hayai.py`'s modules (DSCProjector with its
    depthwise mix and VisualCausalFlow, StaticDepthFusion, the GQA decoder) and
    `_reference_generate`, cross-checked against Koharu's Rust port of the same
    revision. The training-only IDS head (decoder.ids_*) is not built.
Deliberate deviations, marked [shiori]:
  - no transformers PreTrainedModel/config plumbing;
  - batched generation masks the zero-padded vision tokens of shorter images (as
    upstream v2.7 also does) and everything before the decoder reads only a crop's
    own tokens, so a crop reads the same whether it is decoded alone or in a batch;
  - on CUDA the decode steps replay as captured CUDA graphs (_DecodeGraph).
'''

import logging
import math
import os
from collections import OrderedDict
from functools import lru_cache
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# =======================================================
# Image processor (upstream processing_hayai.py, HayaiImageProcessor)
# =======================================================
PATCH_SIZE = 16
AUTO_PATCH_TIERS = (128, 192, 256, 384, 512)
MIN_PATCHES = 64
MAX_SCALE = 4.0
PAD_TO_MULTIPLE_OF = 8


@lru_cache(maxsize=16384)
def _naflex_target_size(
    height: int,
    width: int,
    max_patches: int = 256,
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Tuple[int, int, int, int]:
    scale_min, scale_max = 1e-5, max_scale
    while (scale_max - scale_min) >= 1e-5:
        scale = 0.5 * (scale_min + scale_max)
        th = max(patch_size, int(math.ceil(height * scale / patch_size)) * patch_size)
        tw = max(patch_size, int(math.ceil(width * scale / patch_size)) * patch_size)
        if (th // patch_size) * (tw // patch_size) <= max_patches:
            scale_min = scale
        else:
            scale_max = scale

    th = max(patch_size, int(math.ceil(height * scale_min / patch_size)) * patch_size)
    tw = max(patch_size, int(math.ceil(width * scale_min / patch_size)) * patch_size)
    nh, nw = th // patch_size, tw // patch_size

    if nh * nw < min_patches:
        s_min, s_max = scale_min, 100.0
        target_min = min(min_patches, max_patches)
        while (s_max - s_min) >= 1e-5:
            s = 0.5 * (s_min + s_max)
            th = max(patch_size, int(math.ceil(height * s / patch_size)) * patch_size)
            tw = max(patch_size, int(math.ceil(width * s / patch_size)) * patch_size)
            if (th // patch_size) * (tw // patch_size) <= target_min:
                s_min = s
            else:
                s_max = s
        th = max(patch_size, int(math.ceil(height * s_min / patch_size)) * patch_size)
        tw = max(patch_size, int(math.ceil(width * s_min / patch_size)) * patch_size)
        nh, nw = th // patch_size, tw // patch_size

    return th, tw, nh, nw


@lru_cache(maxsize=16384)
def _select_best_max_patches(
    height: int,
    width: int,
    patch_size: int = 16,
    min_patches: int = 64,
    max_scale: float = 4.0,
) -> Tuple[int, int, int]:
    '''Upstream's "auto" budget: (tier, n_patches, m_vis_tokens). Kept verbatim, including its
    nesting: the square-crop 512 rule sits inside the non-square branch, so it never fires.'''
    info = {}
    for mp in AUTO_PATCH_TIERS:
        th, tw, nh, nw = _naflex_target_size(
            height, width, max_patches=mp, patch_size=patch_size, min_patches=min_patches, max_scale=max_scale,
        )
        m_vis = ((nh + 1) // 2) * ((nw + 1) // 2)
        info[mp] = (nh * nw, min(th / max(1, height), tw / max(1, width)), m_vis)

    n128, s128, m128 = info[128]
    n192, s192, m192 = info[192]
    n256, s256, m256 = info[256]
    n384, s384, m384 = info[384]
    n512, _, m512 = info[512]

    if n128 == n512:
        return 128, n128, m128

    h_safe = max(1, height)
    w_safe = max(1, width)
    aspect = max(h_safe, w_safe) / min(h_safe, w_safe)
    w_over_h = w_safe / h_safe
    is_square = 0.77 <= w_over_h <= 1.30
    is_horizontal = w_over_h > 1.30

    if not is_square:
        if not is_horizontal and s128 >= 1.65 and aspect < 3.8:
            return 128, n128, m128
        if is_horizontal and s128 >= 2.35 and aspect < 3.2:
            return 128, n128, m128

        if is_square:
            if s384 < 0.75:
                return 512, n512, m512
        else:
            if (
                s384 < 1.05
                or (aspect >= 5.5 and s384 < 1.55)
                or (aspect >= 7.5 and s384 < 2.00)
            ):
                return 512, n512, m512

    if n384 > n256:
        if (
            s256 < 1.28
            or (is_square and s256 < 2.20)
            or (is_horizontal and s256 < 1.45)
            or (aspect >= 3.8 and s256 < 1.75)
            or (aspect >= 5.0 and s256 < 2.20)
        ):
            return 384, n384, m384

    if n192 == n128:
        return 128, n128, m128
    if n256 == n192:
        return 192, n192, m192
    if not is_square:
        if not is_horizontal and s192 >= 1.55 and aspect < 3.6:
            return 192, n192, m192
        if is_horizontal and s192 >= 1.85 and aspect < 3.0:
            return 192, n192, m192

    return 256, n256, m256


def vision_tokens(image: np.ndarray, max_patches='auto') -> int:
    '''Decoder vision tokens of a crop at this budget (upstream plan_batches sorts by it).'''
    h, w = image.shape[:2]
    if max_patches == 'auto':
        return _select_best_max_patches(h, w, PATCH_SIZE, MIN_PATCHES, MAX_SCALE)[2]
    _, _, nh, nw = _naflex_target_size(h, w, int(max_patches), PATCH_SIZE, MIN_PATCHES, MAX_SCALE)
    return ((nh + 1) // 2) * ((nw + 1) // 2)


def preprocess(images: List[np.ndarray], max_patches='auto'):
    '''RGB uint8 HWC arrays -> (pixel_values, pixel_attention_mask, spatial_shapes), as upstream
    HayaiImageProcessor.preprocess: patches padded to the batch's longest crop rounded up to 8,
    scaled to [-1, 1] in fp16 (its default dtype).'''
    decoded = []
    for img in images:
        h, w = img.shape[:2]
        mp = (_select_best_max_patches(h, w, PATCH_SIZE, MIN_PATCHES, MAX_SCALE)[0]
              if max_patches == 'auto' else int(max_patches))
        th, tw, nh, nw = _naflex_target_size(h, w, mp, PATCH_SIZE, MIN_PATCHES, MAX_SCALE)
        if (tw, th) != (w, h):
            img = np.asarray(Image.fromarray(np.ascontiguousarray(img)).convert('RGB')
                             .resize((tw, th), resample=Image.Resampling.BILINEAR), dtype=np.uint8)
        decoded.append((np.ascontiguousarray(img).reshape(nh, PATCH_SIZE, nw, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4), nh, nw))

    patch_dim = PATCH_SIZE * PATCH_SIZE * 3
    mult = PAD_TO_MULTIPLE_OF
    max_valid = max(nh * nw for _, nh, nw in decoded)
    n_keep = max(mult, ((max_valid + mult - 1) // mult) * mult)
    pv_u8 = np.zeros((len(decoded), n_keep, patch_dim), dtype=np.uint8)
    mask = torch.zeros((len(decoded), n_keep), dtype=torch.long)
    shapes = torch.empty((len(decoded), 2), dtype=torch.long)
    for j, (p_view, nh, nw) in enumerate(decoded):
        pv_u8[j, :nh * nw] = p_view.reshape(nh * nw, patch_dim)
        mask[j, :nh * nw] = 1
        shapes[j, 0], shapes[j, 1] = nh, nw
    pixel_values = torch.from_numpy(pv_u8).to(torch.float16) * (2.0 / 255.0) - 1.0
    return pixel_values, mask, shapes


# =======================================================
# SigLIP2 vision tower (google/siglip2-base-patch16-naflex vision config)
# =======================================================
class Siglip2VisionEmbeddings(nn.Module):
    def __init__(self, embed_dim: int = 768, num_patches: int = 256, num_channels: int = 3):
        super().__init__()
        self.patch_embedding = nn.Linear(num_channels * PATCH_SIZE * PATCH_SIZE, embed_dim)
        self.position_embedding_size = int(num_patches ** 0.5)
        self.position_embedding = nn.Embedding(num_patches, embed_dim)

    @staticmethod
    def resize_positional_embeddings(positional_embeddings: torch.Tensor, spatial_shapes: List[Tuple[int, int]],
                                     max_length: int) -> torch.Tensor:
        '''Each image's antialiased bilinear resize of the base grid; padded patches get none
        (as upstream v2.7 adds them only to a crop's own patches).'''
        embed_dim = positional_embeddings.shape[-1]
        source_dtype = positional_embeddings.dtype
        result = torch.zeros((len(spatial_shapes), max_length, embed_dim), device = positional_embeddings.device,
                             dtype = source_dtype)
        positional_embeddings = positional_embeddings.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        for i, (height, width) in enumerate(spatial_shapes):
            resized = F.interpolate(positional_embeddings, size = (height, width), mode = 'bilinear',
                                    align_corners = False, antialias = True)
            result[i, : height * width] = resized.reshape(embed_dim, height * width).transpose(0, 1).to(source_dtype)
        return result

    def forward(self, pixel_values: torch.Tensor, spatial_shapes: List[Tuple[int, int]]) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values.to(dtype = self.patch_embedding.weight.dtype))
        positional_embeddings = self.position_embedding.weight.reshape(
            self.position_embedding_size, self.position_embedding_size, -1)
        return patch_embeds + self.resize_positional_embeddings(positional_embeddings, spatial_shapes, pixel_values.shape[1])


class Siglip2Attention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, s, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, s, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, s, -1, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask = attention_mask, scale = self.head_dim ** -0.5)
        return self.out_proj(out.transpose(1, 2).reshape(b, s, -1))


class Siglip2MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate = 'tanh'))


class Siglip2EncoderLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim, eps = eps)
        self.self_attn = Siglip2Attention(embed_dim, num_heads)
        self.layer_norm2 = nn.LayerNorm(embed_dim, eps = eps)
        self.mlp = Siglip2MLP(embed_dim, intermediate_size)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.layer_norm1(hidden_states), attention_mask)
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class Siglip2Encoder(nn.Module):
    def __init__(self, num_layers: int, **layer_kwargs):
        super().__init__()
        self.layers = nn.ModuleList([Siglip2EncoderLayer(**layer_kwargs) for _ in range(num_layers)])


class Siglip2VisionTransformer(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12, num_layers: int = 12,
                 intermediate_size: int = 3072, eps: float = 1e-6):
        super().__init__()
        self.embeddings = Siglip2VisionEmbeddings(embed_dim)
        self.encoder = Siglip2Encoder(num_layers, embed_dim = embed_dim, num_heads = num_heads,
                                      intermediate_size = intermediate_size, eps = eps)
        self.post_layernorm = nn.LayerNorm(embed_dim, eps = eps)
        # The pooling head in the checkpoint (vision_model.head.*) is unused: Hayai reads the hidden states.

    def forward(self, pixel_values: torch.Tensor, pixel_attention_mask: torch.Tensor,
                spatial_shapes: List[Tuple[int, int]], keep: Optional[Callable] = None):
        '''(keep(input) of every layer, the embeddings first: the depths Hayai fuses; last hidden state).
        `keep` reduces each depth as it is made, so the full states are never all held at once.'''
        hidden_states = self.embeddings(pixel_values, spatial_shapes)
        # bidirectional key-padding mask
        attention_mask = pixel_attention_mask.bool()[:, None, None, :]
        kept = []
        for layer in self.encoder.layers:
            if keep is not None:
                kept.append(keep(hidden_states))
            hidden_states = layer(hidden_states, attention_mask)
        return kept, self.post_layernorm(hidden_states)


class Siglip2VisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = Siglip2VisionTransformer()

    def forward(self, **kwargs):
        return self.vision_model(**kwargs)


# =======================================================
# Hayai decoder (upstream modeling_hayai.py)
# =======================================================
TEXT_ROPE_OFFSET = 64.0     # HayaiConfig's default; the released config.json leaves it out


def compute_batch_2d_mrope_freqs(spatial_shapes: torch.Tensor, m_vision: int, n_text: int,
                                 d_head: int = 64, theta: float = 10000.0, device="cuda",
                                 text_offset: float = TEXT_ROPE_OFFSET):
    '''Upstream _compute_2d_mrope_compiled: (cos, sin) of (b, m_vision + n_text, d_head // 2). A
    vision token's angles are (row, column) on its merged grid, padding tokens' are 0, text
    positions start at text_offset.'''
    d_axis = d_head // 2
    freqs = 1.0 / (theta ** (torch.arange(0, d_axis, 2, device=device).float() / d_axis))
    b = spatial_shapes.shape[0]
    ss = spatial_shapes.to(device)
    h, w = ss[:, 0:1], ss[:, 1:2]
    p = torch.arange(m_vision, device=device)[None]
    wc = w.clamp(min=1)
    y = (p // wc).float()
    x = (p % wc).float()
    ang = torch.cat([y[..., None] * freqs, x[..., None] * freqs], dim=-1)
    ang = torch.where((p < h * w)[..., None], ang, torch.zeros_like(ang))

    t = torch.arange(n_text, device=device, dtype=torch.float32) + text_offset
    t_ang = torch.outer(t, freqs)
    t_ang = torch.cat([t_ang, t_ang], dim=-1)

    ang = torch.cat([ang, t_ang[None].expand(b, -1, -1)], dim=1)
    return ang.cos(), ang.sin()


def text_rope_tables(n: int, device, d_axis: int = 32, theta: float = 10000.0,
                     text_offset: float = TEXT_ROPE_OFFSET):
    '''(cos, sin) of text positions 0..n-1 (upstream _FastEngine._text_tables).'''
    freqs = 1.0 / (theta ** (torch.arange(0, d_axis, 2, device=device).float() / d_axis))
    t = torch.arange(n, device=device, dtype=torch.float32) + text_offset
    a = torch.outer(t, freqs)
    a = torch.cat([a, a], dim=-1)
    return torch.cos(a), torch.sin(a)


def apply_rotary_emb_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    x = x.float()
    x_complex = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
    freqs_complex = torch.view_as_complex(torch.stack([cos, sin], dim=-1).float().contiguous())
    out_complex = x_complex * freqs_complex.unsqueeze(2)
    out = torch.view_as_real(out_complex).flatten(-2)
    return out.to(orig_dtype)


class RMSNorm(nn.Module):
    '''Upstream v2.7 _compiled_rmsnorm: computed in fp32, returned in the input's dtype.'''
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def merge_blocks(spatial_shapes: torch.Tensor, shapes: List[Tuple[int, int]], n: int):
    '''Upstream _unshuffle_2x2_gather's indices: for each merged token of each crop, the flat
    (b * n) rows of its 2x2 patch block, clamped into the crop's grid (which replicate-pads its
    bottom and right edges). Tokens past a crop's own merged grid gather clamped in-grid rows;
    they are masked downstream. Returns (idx (4, b * L), new_shapes (b, 2), L).'''
    dev = spatial_shapes.device
    b = len(shapes)
    L = max(1, max(((h + 1) // 2) * ((w + 1) // 2) for h, w in shapes))
    ss = spatial_shapes.long()
    h, w = ss[:, 0], ss[:, 1]
    ho, wo = (h + 1) // 2, (w + 1) // 2
    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    woc = wo.clamp(min=1)[:, None]
    oy, ox = p // woc, p % woc
    h_max = (h - 1).clamp(min=0)[:, None]
    w_max = (w - 1).clamp(min=0)[:, None]
    y0, y1 = torch.minimum(oy * 2, h_max), torch.minimum(oy * 2 + 1, h_max)
    x0, x1 = torch.minimum(ox * 2, w_max), torch.minimum(ox * 2 + 1, w_max)
    w_col = w[:, None]
    b_off = (torch.arange(b, device=dev, dtype=torch.long) * n)[:, None]
    idx = torch.stack([b_off + y0 * w_col + x0, b_off + y0 * w_col + x1,
                       b_off + y1 * w_col + x0, b_off + y1 * w_col + x1]).reshape(4, -1)
    return idx, torch.stack([ho, wo], dim=1), L


def pool_blocks(state: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    '''Upstream _pool_2x2_enc_state's pooling: the mean of each merged token's 2x2 block.'''
    b, n, d = state.shape
    flat = state.reshape(b * n, d)
    pooled = (flat.index_select(0, idx[0]) + flat.index_select(0, idx[1])
              + flat.index_select(0, idx[2]) + flat.index_select(0, idx[3])) * 0.25
    return pooled.view(b, -1, d)


def _dw_gather_mix(flat: torch.Tensor, base: torch.Tensor, h: torch.Tensor, w: torch.Tensor, L: int,
                   dw_weight: torch.Tensor, dw_bias: torch.Tensor) -> torch.Tensor:
    '''Upstream _dw_gather_mix_compiled: each token plus a depthwise 3x3 filter over its
    neighbours on its crop's merged grid, clamped into the grid.'''
    b = base.shape[0]
    d = flat.shape[-1]
    dev = flat.device
    dt = flat.dtype

    p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
    w_col = w[:, None]
    woc = w_col.clamp(min=1)
    oy = p // woc
    ox = p % woc

    h_max = (h - 1).clamp(min=0)[:, None]
    w_max = (w - 1).clamp(min=0)[:, None]

    sy0 = (oy - 1).clamp(min=0)
    sy1 = torch.minimum(oy, h_max)
    sy2 = torch.minimum(oy + 1, h_max)

    sx0 = (ox - 1).clamp(min=0)
    sx1 = torch.minimum(ox, w_max)
    sx2 = torch.minimum(ox + 1, w_max)

    b_off = base[:, None]
    r0 = b_off + sy0 * w_col
    r1 = b_off + sy1 * w_col
    r2 = b_off + sy2 * w_col

    idx9 = torch.cat([(r + sx).reshape(-1) for r in (r0, r1, r2) for sx in (sx0, sx1, sx2)], dim=0)
    gathers = flat.index_select(0, idx9).view(9, b, L, d)
    acc = (gathers * dw_weight.to(dt)[:, None, None, :]).sum(dim=0)
    acc = acc + dw_bias.to(dt)
    return gathers[4] + acc


class VisualCausalFlow(nn.Module):
    '''Gated attention over the merged grid: half the heads read it row by row, the other half
    column by column from the right, each token seeing only its crop's tokens up to itself.'''
    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.flow_gate = nn.Parameter(torch.zeros(d_model))

    @staticmethod
    def build_dual_causal_mask(new_shapes: torch.Tensor, L: int, n_heads: int, dtype: torch.dtype) -> torch.Tensor:
        dev = new_shapes.device
        b = new_shapes.shape[0]
        ho = new_shapes[:, 0:1].clamp(min=1)
        wo = new_shapes[:, 1:2].clamp(min=1)
        lens = ho * wo

        p = torch.arange(L, device=dev, dtype=torch.long)[None, :]
        valid = p < lens
        horiz_causal = (p[:, :, None] >= p[:, None, :]) & valid[:, None, :]

        oy = p // wo
        ox = p % wo
        vert_rank = (wo - 1 - ox).clamp(min=0) * ho + oy
        vert_causal = (vert_rank[:, :, None] >= vert_rank[:, None, :]) & valid[:, None, :]

        # a token past its crop's grid sees the first one, so no row is empty
        p0_mask = (torch.arange(L, device=dev, dtype=torch.long) == 0)[None, None, :]
        horiz_causal = horiz_causal | ((~valid[:, :, None]) & p0_mask)
        vert_causal = vert_causal | ((~valid[:, :, None]) & p0_mask)

        h_half = n_heads // 2
        dual_bool = torch.cat(
            [
                horiz_causal.unsqueeze(1).expand(b, h_half, L, L),
                vert_causal.unsqueeze(1).expand(b, n_heads - h_half, L, L),
            ],
            dim=1,
        )
        zero_dt = torch.zeros((), dtype=dtype, device=dev)
        neginf_dt = torch.full((), float("-inf"), dtype=dtype, device=dev)
        return torch.where(dual_bool, zero_dt, neginf_dt)

    def forward(self, x: torch.Tensor, new_shapes: torch.Tensor) -> torch.Tensor:
        b, L, d = x.shape
        dt = x.dtype
        qkv = F.linear(self.norm(x), self.wqkv.weight.to(dt))
        q, k, v = (t.transpose(1, 2) for t in qkv.view(b, L, 3, self.n_heads, self.d_head).unbind(2))
        mask = self.build_dual_causal_mask(new_shapes, L, self.n_heads, q.dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, L, d)
        return x + F.linear(attn_out, self.wo.weight.to(attn_out.dtype)) * self.flow_gate.to(dt)


class DSCProjector(nn.Module):
    '''Each 2x2 patch block becomes one token (pixel-unshuffle order), mixed with its 3x3
    neighbours, then read in both writing directions by VisualCausalFlow.'''
    def __init__(self, d_vision: int = 768, d_model: int = 512, downscale_factor: int = 2):
        super().__init__()
        assert downscale_factor == 2, 'upstream gathers 2x2 blocks'
        unshuffle_dim = d_vision * (downscale_factor ** 2)
        self.norm = nn.LayerNorm(unshuffle_dim)
        self.mlp = nn.Sequential(
            nn.Linear(unshuffle_dim, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False)
        )
        self.dw_weight = nn.Parameter(torch.zeros(9, d_model))
        self.dw_bias = nn.Parameter(torch.zeros(d_model))
        self.causal_flow = VisualCausalFlow(d_model=d_model, n_heads=8)
        self.out_norm = RMSNorm(d_model)

    def forward(self, visual_features: torch.Tensor, idx: torch.Tensor, new_shapes: torch.Tensor) -> torch.Tensor:
        b, n, d = visual_features.shape
        L = idx.size(1) // b
        tokens = (visual_features.reshape(b * n, d).index_select(0, idx.reshape(-1))
                  .view(4, b, L, d).permute(1, 2, 3, 0).reshape(b, L, d * 4))
        h = self.mlp(self.norm(tokens))
        base = torch.arange(b, device=h.device, dtype=torch.long) * L
        h = _dw_gather_mix(h.reshape(b * L, -1), base, new_shapes[:, 0], new_shapes[:, 1], L,
                           self.dw_weight, self.dw_bias)
        h = self.causal_flow(h, new_shapes)
        return self.out_norm(h)


class StaticDepthFusion(nn.Module):
    '''Every encoder depth, pooled over the projector's 2x2 blocks, normalized and projected,
    mixed per decoder layer by a softmax over depths and scaled per channel: one residual onto
    the visual tokens before each decoder layer.'''
    def __init__(self, d_vision: int = 768, d_model: int = 512, n_decoder_layers: int = 12, n_encoder_depths: int = 12):
        super().__init__()
        self.norms = nn.ModuleList([RMSNorm(d_vision) for _ in range(n_encoder_depths)])
        self.wo = nn.Linear(d_vision, d_model, bias=False)
        self.gamma = nn.Parameter(torch.zeros(n_decoder_layers, d_model))
        self.depth_logits = nn.Parameter(torch.zeros(n_decoder_layers, n_encoder_depths))

    def forward(self, pooled: List[torch.Tensor]) -> torch.Tensor:
        '''pooled: each depth's pool_blocks(), embeddings first -> fp32 (n_decoder_layers, b, L, d_model).'''
        dt = pooled[0].dtype
        w = self.wo.weight.to(dt)
        P = torch.stack([F.linear(norm(p), w) for norm, p in zip(self.norms, pooled)], dim=0)
        alpha = self.depth_logits.float().softmax(dim=-1).to(P.dtype)
        mixed = torch.einsum("jl,lbnd->jbnd", alpha, P)
        return mixed.float() * self.gamma.float()[:, None, None, :]


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, h_q: int = 8, h_kv: int = 2, d_head: int = 64):
        super().__init__()
        self.h_q = h_q
        self.h_kv = h_kv
        self.d_head = d_head
        self.num_queries_per_kv = h_q // h_kv
        self.w_q = nn.Linear(d_model, h_q * d_head, bias=False)
        self.w_k = nn.Linear(d_model, h_kv * d_head, bias=False)
        self.w_v = nn.Linear(d_model, h_kv * d_head, bias=False)
        self.w_o = nn.Linear(h_q * d_head, d_model, bias=False)
        self.q_norm = RMSNorm(d_head)
        self.k_norm = RMSNorm(d_head)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None,
                cos_sin: tuple = None, kv_cache: dict = None,
                layer_idx: int = None, cache_seqlens: int = 0) -> torch.Tensor:
        b, s, _ = x.shape

        q = self.w_q(x).view(b, s, self.h_q, self.d_head)
        k = self.w_k(x).view(b, s, self.h_kv, self.d_head)
        v = self.w_v(x).view(b, s, self.h_kv, self.d_head)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if cos_sin is not None:
            cos, sin = cos_sin
            q = apply_rotary_emb_2d(q, cos, sin)
            k = apply_rotary_emb_2d(k, cos, sin)

        if kv_cache is not None:
            k_cache, v_cache = kv_cache[layer_idx]
            k_cache[:, :, cache_seqlens:cache_seqlens + s] = k.transpose(1, 2)
            v_cache[:, :, cache_seqlens:cache_seqlens + s] = v.transpose(1, 2)
            total_len = cache_seqlens + s
            k = k_cache[:, :, :total_len].contiguous()
            v = v_cache[:, :, :total_len].contiguous()

        q_t = q.transpose(1, 2)

        if kv_cache is None:
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)
        else:
            k_t = k
            v_t = v

        sdpa_kwargs = {"attn_mask": mask, "dropout_p": 0.0, "is_causal": False}

        if self.h_kv != self.h_q:
            try:
                context = F.scaled_dot_product_attention(q_t, k_t, v_t, enable_gqa=True, **sdpa_kwargs)
            except TypeError:
                k_t_rep = k_t.repeat_interleave(self.num_queries_per_kv, dim=1)
                v_t_rep = v_t.repeat_interleave(self.num_queries_per_kv, dim=1)
                context = F.scaled_dot_product_attention(q_t, k_t_rep, v_t_rep, **sdpa_kwargs)
        else:
            context = F.scaled_dot_product_attention(q_t, k_t, v_t, **sdpa_kwargs)

        return self.w_o(context.transpose(1, 2).contiguous().view(b, s, -1))

    def step(self, x, cos, sin, k_cache, v_cache, pos, mask):
        '''[shiori] One decode position for a captured graph: this token's key and value go to the
        cache at `pos` (a 1-element device tensor, so one graph serves every position) and the
        query attends over the whole fixed-length cache under `mask`.'''
        b = x.size(0)
        q = self.q_norm(self.w_q(x).view(b, 1, self.h_q, self.d_head))
        k = self.k_norm(self.w_k(x).view(b, 1, self.h_kv, self.d_head))
        v = self.w_v(x).view(b, 1, self.h_kv, self.d_head)
        q = apply_rotary_emb_2d(q, cos, sin)
        k = apply_rotary_emb_2d(k, cos, sin)
        k_cache.index_copy_(2, pos, k.transpose(1, 2).to(k_cache.dtype))
        v_cache.index_copy_(2, pos, v.transpose(1, 2).to(v_cache.dtype))
        context = F.scaled_dot_product_attention(q.transpose(1, 2), k_cache, v_cache, attn_mask=mask,
                                                 dropout_p=0.0, is_causal=False, enable_gqa=True)
        return self.w_o(context.transpose(1, 2).contiguous().view(b, 1, -1))


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, h_q: int, h_kv: int, d_ffn: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, h_q, h_kv)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ffn)
        self.attn_res_scale = nn.Parameter(torch.ones(d_model))
        self.ffn_res_scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None,
                cos_sin: tuple = None, kv_cache: dict = None,
                layer_idx: int = None, cache_seqlens: int = 0) -> torch.Tensor:
        x = x + self.attn_res_scale * self.attn(
            self.attn_norm(x), mask=mask, cos_sin=cos_sin,
            kv_cache=kv_cache, layer_idx=layer_idx, cache_seqlens=cache_seqlens
        )
        x = x + self.ffn_res_scale * self.ffn(self.ffn_norm(x))
        return x

    def step(self, x, cos, sin, k_cache, v_cache, pos, mask):
        '''[shiori] forward() for one decode position of a captured graph (see attention step).'''
        x = x + self.attn_res_scale * self.attn.step(self.attn_norm(x), cos, sin, k_cache, v_cache, pos, mask)
        x = x + self.ffn_res_scale * self.ffn(self.ffn_norm(x))
        return x


class VisualCausalOCRDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 512, d_vision: int = 768,
                 d_ffn: int = 2048, n_layers: int = 12, n_vision_layers: int = 12):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.projector = DSCProjector(d_vision, d_model, downscale_factor=2)
        self.depth_fusion = StaticDepthFusion(d_vision=d_vision, d_model=d_model,
                                              n_decoder_layers=n_layers, n_encoder_depths=n_vision_layers)
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, h_q=8, h_kv=2, d_ffn=d_ffn)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)
        self._mask_cache = {}

    def generate_block_causal_mask(self, m_vision: int, n_text: int, device) -> torch.Tensor:
        key = (m_vision, n_text, str(device))
        if key not in self._mask_cache:
            total_len = m_vision + n_text
            mask = torch.zeros((total_len, total_len), dtype=torch.float32, device=device)
            mask[:m_vision, m_vision:] = -1e9
            text_causal = torch.triu(torch.ones((n_text, n_text), dtype=torch.float32, device=device), diagonal=1) * -1e9
            mask[m_vision:, m_vision:] = text_causal
            self._mask_cache[key] = mask.unsqueeze(0).unsqueeze(0)
        return self._mask_cache[key]


class _DecodeGraph:
    '''[shiori] Greedy decode steps replayed as one captured CUDA graph each.

    Eagerly a step is ~500 small kernels launched from Python, and on Windows the launches cost
    more than the work, so decoding is launch-bound. Here one step (embed, 12 layers, head,
    argmax, bookkeeping) is captured once per padded batch size and cache length, then
    replayed: one launch per step. Shapes must stay fixed for that, so the cache has a fixed
    length, the position lives on the device, and a mask hides the slots not written yet. The
    step computes what the eager loop computes; attending over the fixed length (masked) instead
    of the written prefix can round differently in the last bits. Depth fusion and the
    projector only shape the prefill, which writes this graph's cache directly.'''

    GRAPHS_KEPT = 8

    def __init__(self, model, batch, length, dtype, device, max_new_tokens, eos_id, pad_id):
        attn = model.decoder.layers[0].attn
        shape = (batch, attn.h_kv, length, attn.d_head)
        self.model, self.batch, self.length = model, batch, length
        self.eos_id, self.pad_id = eos_id, pad_id
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in model.decoder.layers]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in model.decoder.layers]
        self.tok = torch.zeros(batch, dtype=torch.long, device=device)
        self.out = torch.zeros(batch, dtype=torch.long, device=device)
        self.unfinished = torch.zeros(batch, dtype=torch.bool, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.idx = torch.zeros(1, dtype=torch.long, device=device)
        self.mask = torch.zeros((batch, 1, 1, length), dtype=torch.float32, device=device)
        self.cos, self.sin = text_rope_tables(max_new_tokens + 1, device)
        self.graph = None

    def _step(self):
        dec = self.model.decoder
        # Weight-cast caching is incompatible with capture; the casts become part of the graph.
        with torch.autocast(device_type='cuda', dtype=torch.float16, cache_enabled=False):
            x = dec.token_embeddings(self.tok.unsqueeze(1))
            cos = self.cos.index_select(0, self.idx).expand(self.batch, 1, -1)
            sin = self.sin.index_select(0, self.idx).expand(self.batch, 1, -1)
            self.mask.index_fill_(3, self.pos, 0.0)
            for i, layer in enumerate(dec.layers):
                x = layer.step(x, cos, sin, self.k[i], self.v[i], self.pos, self.mask)
            logits = dec.output_head(dec.final_norm(x))[:, -1, :]
            nxt = torch.argmax(logits, dim=-1) * self.unfinished + self.pad_id * (~self.unfinished)
        self.out.copy_(nxt)
        self.unfinished.copy_(self.unfinished & (nxt != self.eos_id) & (nxt != self.pad_id))
        self.tok.copy_(nxt)
        self.pos.add_(1)
        self.idx.add_(1)

    def start(self, next_tokens, unfinished, valid_vis, m_vision):
        '''Load the state the prefill left (it wrote this graph's cache directly) and capture on
        first use. Rows past the real batch attend one slot so their math stays finite.'''
        b = next_tokens.size(0)
        self.tok.fill_(self.pad_id)
        self.tok[:b] = next_tokens
        self.unfinished.zero_()
        self.unfinished[:b] = unfinished
        self.pos.fill_(m_vision + 1)
        self.idx.fill_(1)
        self.mask.fill_(-1e9)
        self.mask[:, 0, 0, 0] = 0.0
        slots = torch.arange(self.length, device=self.mask.device)
        self.mask[:b, 0, 0, :].masked_fill_(slots[None, :] < valid_vis[:, None], 0.0)
        self.mask[:b, 0, 0, m_vision] = 0.0     # the bos token
        if self.graph is None:
            self._capture()

    def _capture(self):
        saved = [t.clone() for t in (self.tok, self.unfinished, self.pos, self.idx, self.mask)]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):          # warm-up before capture, as CUDA graphs require
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        for t, value in zip((self.tok, self.unfinished, self.pos, self.idx, self.mask), saved):
            t.copy_(value)                     # slots the warm-up wrote are rewritten before read
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        # Captured by hand, not with torch.cuda.graph(): when a capture fails, that context manager
        # leaves the capture stream current on this thread, and the eager fallback then fails too.
        # thread_local: the other GPU lanes keep launching work while this lane captures.
        with torch.cuda.stream(torch.cuda.Stream()):
            graph.capture_begin(capture_error_mode='thread_local')
            try:
                self._step()
            finally:
                graph.capture_end()
        self.graph = graph

    def decode(self, generated_tokens, max_new_tokens):
        b = generated_tokens.size(0)
        for step in range(1, max_new_tokens):
            if not self.unfinished[:b].any():
                break
            self.graph.replay()
            generated_tokens[:, step + 1] = self.out[:b]


class HayaiModel(nn.Module):
    def __init__(self, vocab_size: int = 16004, d_model: int = 512, d_vision: int = 768,
                 d_ffn: int = 2048, n_layers: int = 12, n_vision_layers: int = 12):
        super().__init__()
        self.vision_encoder = Siglip2VisionModel()
        self.decoder = VisualCausalOCRDecoder(vocab_size=vocab_size, d_model=d_model, d_vision=d_vision,
                                              d_ffn=d_ffn, n_layers=n_layers, n_vision_layers=n_vision_layers)
        # [shiori] CUDA-graph decoding (_DecodeGraph); MT_HAYAI_GRAPHS=0 turns it off.
        self.graphed_decode = os.environ.get('MT_HAYAI_GRAPHS', '1') != '0'
        self._graphs = OrderedDict()
        self._capture_failures = 0

    CAPTURE_TRIES = 5   # consecutive failed captures before graphs are left off

    def _decode_graph(self, b, m_vision, max_new_tokens, device, eos_id, pad_id):
        '''The graph for this batch, padded to a power of two, and cache length, bucketed by 64.
        Its cache is fp16: attention reads the cache as fp16 under autocast anyway, so storing it
        rounded is bit-identical and takes half the memory.'''
        batch = 1 << (b - 1).bit_length()
        length = -(-(m_vision + 1) // 64) * 64 + max_new_tokens
        key = (batch, length, max_new_tokens, eos_id, pad_id)
        graph = self._graphs.get(key)
        if graph is None:
            graph = self._graphs[key] = _DecodeGraph(self, batch, length, torch.float16, device,
                                                     max_new_tokens, eos_id, pad_id)
            while len(self._graphs) > _DecodeGraph.GRAPHS_KEPT:
                self._graphs.popitem(last=False)
        self._graphs.move_to_end(key)
        return graph

    def _capture_failed(self, graph, error):
        '''A capture fails when something else on the GPU interrupts it (another lane or the
        translator freeing memory, say). This batch decodes eagerly; the graph is captured afresh
        on a later call, and after CAPTURE_TRIES failures in a row graphs are left off.'''
        # The failed capture leaves its CUDA error pending on this thread, and the next kernel
        # launch would report it: consume it with a throwaway launch before the eager decode.
        device = next(self.parameters()).device
        for _ in range(3):
            try:
                torch.zeros(1, device=device).add_(1)
                break
            except Exception:
                continue
        self._graphs = OrderedDict((k, g) for k, g in self._graphs.items() if g is not graph)
        self._capture_failures += 1
        off = self._capture_failures >= self.CAPTURE_TRIES
        if off:
            self.graphed_decode = False
            self._graphs.clear()
        logging.getLogger('manga-translator.hayai').warning(
            f'Hayai CUDA-graph capture failed ({type(error).__name__}: {error}); decoding this batch '
            f'eagerly' + ('; graphs are now off' if off else ', will capture again later'))

    @torch.no_grad()
    def generate(self, pixel_values: torch.Tensor, pixel_attention_mask: torch.Tensor,
                 spatial_shapes: torch.Tensor, bos_id: int, eos_id: int, pad_id: int,
                 max_new_tokens: int = 128) -> List[List[int]]:
        '''Greedy decode (upstream _reference_generate); returns token ids per image with
        bos/eos/pad removed.'''
        device = pixel_values.device
        b = pixel_values.size(0)
        dec = self.decoder
        shapes = [tuple(s) for s in spatial_shapes.tolist()]

        amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            idx, new_shapes, m_vision = merge_blocks(spatial_shapes.to(device), shapes, pixel_values.size(1))
            # Each encoder depth is pooled to the merged grid as it is made: depth fusion reads
            # only that, so the full-resolution states are not kept.
            pooled, vision_hidden = self.vision_encoder(
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                spatial_shapes=shapes,
                keep=lambda state: pool_blocks(state, idx),
            )
            vision_embeddings = dec.projector(vision_hidden, idx, new_shapes)
            depth_res = dec.depth_fusion(pooled)
            del pooled

            bos_tokens = torch.full((b, 1), bos_id, dtype=torch.long, device=device)
            bos_embeddings = dec.token_embeddings(bos_tokens)
            x = torch.cat([vision_embeddings.float(), bos_embeddings.float()], dim=1)

            mask = dec.generate_block_causal_mask(m_vision, 1, device)
            cos_batch, sin_batch = compute_batch_2d_mrope_freqs(new_shapes, m_vision, 1, d_head=64, device=device)

            # [shiori] mask the zero-padded vision tokens of shorter images in the batch
            valid_vis = (new_shapes[:, 0] * new_shapes[:, 1]).to(device)
            max_seq_len = m_vision + max_new_tokens + 1
            pad_positions = torch.arange(m_vision, device=device)[None, :] >= valid_vis[:, None]
            if bool(pad_positions.any()):
                key_pad = torch.zeros((b, 1, 1, max_seq_len), dtype=torch.float32, device=device)
                key_pad[:, 0, 0, :m_vision] = pad_positions.float() * -1e9
                prefill_mask = mask + key_pad[:, :, :, :m_vision + 1]
                step_pad = key_pad
            else:
                prefill_mask = mask
                step_pad = None

            cos_text_all, sin_text_all = text_rope_tables(max_new_tokens + 1, device)

            graph = None
            if self.graphed_decode and device.type == 'cuda':
                graph = self._decode_graph(b, m_vision, max_new_tokens, device, eos_id, pad_id)
            kv_cache = {}
            for i, layer in enumerate(dec.layers):
                if graph is not None:   # [shiori] the prefill fills the graph's own cache
                    kv_cache[i] = (graph.k[i][:b, :, :max_seq_len], graph.v[i][:b, :, :max_seq_len])
                    continue
                k_cache = torch.zeros((b, layer.attn.h_kv, max_seq_len, layer.attn.d_head), dtype=x.dtype, device=device)
                v_cache = torch.zeros((b, layer.attn.h_kv, max_seq_len, layer.attn.d_head), dtype=x.dtype, device=device)
                kv_cache[i] = (k_cache, v_cache)

            cache_seqlens = 0
            for i, layer in enumerate(dec.layers):
                # depth fusion: this layer's residual onto the visual tokens before it runs
                x = torch.cat([x[:, :m_vision] + depth_res[i].to(x.dtype), x[:, m_vision:]], dim=1)
                x = layer(x, mask=prefill_mask, cos_sin=(cos_batch, sin_batch), kv_cache=kv_cache, layer_idx=i, cache_seqlens=cache_seqlens)
            cache_seqlens += x.size(1)

            x_bos = dec.final_norm(x[:, -1:])
            logits = dec.output_head(x_bos)[:, -1, :]

            next_tokens = torch.argmax(logits, dim=-1)
            generated_tokens = torch.full((b, max_new_tokens + 1), pad_id, dtype=torch.long, device=device)
            generated_tokens[:, 0] = bos_id
            generated_tokens[:, 1] = next_tokens
            unfinished = (next_tokens != eos_id) & (next_tokens != pad_id)

            if graph is not None:
                try:
                    graph.start(next_tokens, unfinished, valid_vis, m_vision)
                    self._capture_failures = 0
                except Exception as e:
                    self._capture_failed(graph, e)
                    graph = None
            if graph is not None:
                graph.decode(generated_tokens, max_new_tokens)
            else:
                self._decode_eager(next_tokens, unfinished, generated_tokens, kv_cache, cache_seqlens,
                                   step_pad, cos_text_all, sin_text_all, eos_id, pad_id, max_new_tokens)

        return [[t for t in seq.tolist()[1:] if t not in (eos_id, pad_id)] for seq in generated_tokens]

    def _decode_eager(self, next_tokens, unfinished, generated_tokens, kv_cache, cache_seqlens, step_pad,
                      cos_text_all, sin_text_all, eos_id, pad_id, max_new_tokens):
        '''The upstream decode loop, unchanged, for when no CUDA graph is used.'''
        b = next_tokens.size(0)
        device = next_tokens.device
        with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.float32,
                            enabled=(device.type == "cuda")):
            for step in range(1, max_new_tokens):
                if not unfinished.any(): break
                x_step = self.decoder.token_embeddings(next_tokens.unsqueeze(1))
                cos_step = cos_text_all[step].unsqueeze(0).expand(b, 1, -1)
                sin_step = sin_text_all[step].unsqueeze(0).expand(b, 1, -1)

                step_mask = step_pad[:, :, :, :cache_seqlens + 1] if step_pad is not None else None
                for i, layer in enumerate(self.decoder.layers):
                    x_step = layer(x_step, mask=step_mask, cos_sin=(cos_step, sin_step), kv_cache=kv_cache, layer_idx=i, cache_seqlens=cache_seqlens)
                cache_seqlens += 1

                x_step = self.decoder.final_norm(x_step)
                logits_step = self.decoder.output_head(x_step)[:, -1, :]
                next_tokens = torch.argmax(logits_step, dim=-1) * unfinished + pad_id * (~unfinished)
                generated_tokens[:, step+1] = next_tokens
                unfinished = unfinished & (next_tokens != eos_id) & (next_tokens != pad_id)
