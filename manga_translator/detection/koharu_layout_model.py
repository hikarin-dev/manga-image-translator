'''
Self-contained torch port of Koharu Layout HighRes: RF-DETR Seg 2XL instance
segmentation of a page's text, onomatopoeia, speech bubbles and panels
(https://huggingface.co/mayocream/koharu-layout-highres, Apache-2.0, pinned
revision in koharu_layout.py).

The `rfdetr` package that defines the network needs transformers >= 5.1 and this
venv pins 4.46.3, so the network is written out here in plain torch with the
checkpoint's parameter names (it loads unchanged, strictly). The module tree,
the forward order and the image pre- and post-processing follow Koharu's own
inference-only port, file for file:
  koharu-ml/src/koharu_layout_highres/model.rs      -> LayoutModel
  koharu-ml/src/koharu_layout_highres/processor.rs  -> preprocess, postprocess
at koharu-rs/koharu 3fb220a6c3e265e765d95dfd14d155b0a2f23779, which follows
roboflow/rf-detr 4ab7c18729de9d02ffd0495795d0831b5630f01b.

Deliberate deviations, marked [shiori]:
  - only the last decoder layer's queries are normed and returned (the earlier
    layers' are training outputs the port computes and drops);
  - the sine position embedding of the feature map is not computed (the decoder
    layer takes it and never reads it).
'''

import math
from functools import lru_cache
from typing import List, NamedTuple, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESOLUTION = 1920
PATCH_SIZE = 12
NUM_WINDOWS = 2
DINO_DIM = 384
DINO_HEADS = 6
HIDDEN_DIM = 256
NUM_QUERIES = 300
NUM_CLASSES_WITH_BACKGROUND = 5
GROUP_DETR = 13
DECODER_LAYERS = 6
# The encoder layers whose attention sees the whole page, and the layers after
# which a feature map is taken (counted from 1).
FULL_ATTENTION = (3, 6, 9)
FEATURE_LAYERS = (3, 6, 9, 12)
# Query rows a chunk takes where torch has no fused attention kernel.
ATTENTION_ROWS = 1024


def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    '''
    scaled_dot_product_attention, a chunk of query rows at a time where torch
    falls back to the math kernel: that one holds the whole score matrix, for
    the full-attention layers' 25,604 tokens 6 x 25,604^2 scores, 7.9 GB in
    BF16 and again for their softmax. Each query row's softmax is its own, so
    the chunks give the single call's result.
    '''
    rows = query.shape[2]
    math_kernel = query.is_cuda and torch._fused_sdp_choice(query, key, value) == 0
    if not math_kernel or rows <= ATTENTION_ROWS:
        return F.scaled_dot_product_attention(query, key, value)
    return torch.cat([
        F.scaled_dot_product_attention(query[:, :, start:start + ATTENTION_ROWS], key, value)
        for start in range(0, rows, ATTENTION_ROWS)
    ], dim=2)


# ---------------------------------------------------------------------------
# DINOv2 with windowed attention
# ---------------------------------------------------------------------------
class _PatchEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, DINO_DIM, PATCH_SIZE, stride=PATCH_SIZE)


class DinoEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DINO_DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, DINO_DIM))
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, (RESOLUTION // PATCH_SIZE) ** 2 + 1, DINO_DIM))
        self.patch_embeddings = _PatchEmbeddings()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch = pixel_values.shape[0]
        assert pixel_values.shape[2:] == (RESOLUTION, RESOLUTION)
        embeddings = self.patch_embeddings.projection(pixel_values).flatten(2).transpose(1, 2)
        embeddings = torch.cat([self.cls_token.expand(batch, -1, -1), embeddings], dim=1)
        embeddings = embeddings + self.position_embeddings

        side = RESOLUTION // PATCH_SIZE
        per_window = side // NUM_WINDOWS
        cls = embeddings[:, :1].repeat(NUM_WINDOWS ** 2, 1, 1)
        windows = (embeddings[:, 1:]
                   .view(batch, side, side, DINO_DIM)
                   .reshape(batch * NUM_WINDOWS, per_window, NUM_WINDOWS, per_window, DINO_DIM)
                   .permute(0, 2, 1, 3, 4)
                   .reshape(batch * NUM_WINDOWS ** 2, per_window * per_window, DINO_DIM))
        return torch.cat([cls, windows], dim=1)


class _SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(DINO_DIM, DINO_DIM)
        self.key = nn.Linear(DINO_DIM, DINO_DIM)
        self.value = nn.Linear(DINO_DIM, DINO_DIM)


class _SelfOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(DINO_DIM, DINO_DIM)


class DinoAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = _SelfAttention()
        self.output = _SelfOutput()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        head_dim = DINO_DIM // DINO_HEADS

        def project(linear: nn.Linear) -> torch.Tensor:
            return linear(hidden_states).view(batch, length, DINO_HEADS, head_dim).permute(0, 2, 1, 3)

        context = attention(project(self.attention.query), project(self.attention.key),
                            project(self.attention.value))
        context = context.permute(0, 2, 1, 3).contiguous().view(batch, length, DINO_DIM)
        return self.output.dense(context)


class DinoMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DINO_DIM, DINO_DIM * 4)
        self.fc2 = nn.Linear(DINO_DIM * 4, DINO_DIM)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states)))


class _LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(DINO_DIM))


class DinoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DINO_DIM, eps=1e-6)
        self.attention = DinoAttention()
        self.layer_scale1 = _LayerScale()
        self.norm2 = nn.LayerNorm(DINO_DIM, eps=1e-6)
        self.mlp = DinoMlp()
        self.layer_scale2 = _LayerScale()

    def forward(self, hidden_states: torch.Tensor, full_attention: bool) -> torch.Tensor:
        shortcut = hidden_states
        windows = NUM_WINDOWS ** 2
        if full_attention:
            count, length, dim = hidden_states.shape
            hidden_states = hidden_states.view(count // windows, windows * length, dim)
        attended = self.attention(self.norm1(hidden_states))
        if full_attention:
            count, length, dim = attended.shape
            attended = attended.view(count * windows, length // windows, dim)
        hidden_states = shortcut + attended * self.layer_scale1.lambda1
        return hidden_states + self.mlp(self.norm2(hidden_states)) * self.layer_scale2.lambda1


class _DinoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList(DinoLayer() for _ in range(12))


class DinoBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = DinoEmbeddings()
        self.encoder = _DinoEncoder()
        self.layernorm = nn.LayerNorm(DINO_DIM, eps=1e-6)

    def forward(self, pixel_values: torch.Tensor) -> List[torch.Tensor]:
        hidden_states = self.embeddings(pixel_values)
        outputs = []
        for index, layer in enumerate(self.encoder.layer):
            hidden_states = layer(hidden_states, index in FULL_ATTENTION)
            if index + 1 in FEATURE_LAYERS:
                outputs.append(self._feature_map(pixel_values, hidden_states))
        return outputs

    def _feature_map(self, pixel_values: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.layernorm(hidden_states)[:, 1:]
        batch = pixel_values.shape[0]
        height = pixel_values.shape[2] // PATCH_SIZE
        width = pixel_values.shape[3] // PATCH_SIZE
        windows = NUM_WINDOWS ** 2
        count, tokens, _ = hidden_states.shape
        # The upstream window reconstruction, including its height/width
        # ordering quirk.
        return (hidden_states
                .reshape(count // windows, windows * tokens, DINO_DIM)
                .reshape(batch * NUM_WINDOWS, NUM_WINDOWS, height // NUM_WINDOWS,
                         width // NUM_WINDOWS, DINO_DIM)
                .permute(0, 2, 1, 3, 4)
                .reshape(batch, height, width, DINO_DIM)
                .permute(0, 3, 1, 2)
                .contiguous())


# ---------------------------------------------------------------------------
# Multi-scale projector (one scale)
# ---------------------------------------------------------------------------
class ChannelLayerNorm(nn.LayerNorm):
    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        return super().forward(xs.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvX(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, kernel: int):
        super().__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, kernel, padding=kernel // 2, bias=False)
        self.bn = ChannelLayerNorm(output_channels, eps=1e-6)

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.conv(xs.contiguous())))


class Bottleneck(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.cv1 = ConvX(channels, channels, 3)
        self.cv2 = ConvX(channels, channels, 3)

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        return self.cv2(self.cv1(xs))


class C2f(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.hidden_channels = output_channels // 2
        self.cv1 = ConvX(input_channels, self.hidden_channels * 2, 1)
        self.cv2 = ConvX(self.hidden_channels * 5, output_channels, 1)
        self.m = nn.ModuleList(Bottleneck(self.hidden_channels) for _ in range(3))

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        values = list(self.cv1(xs).split([self.hidden_channels, self.hidden_channels], dim=1))
        for bottleneck in self.m:
            values.append(bottleneck(values[-1]))
        return self.cv2(torch.cat(values, dim=1))


class MultiScaleProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(C2f(DINO_DIM * 4, HIDDEN_DIM), ChannelLayerNorm(HIDDEN_DIM, eps=1e-6)),
        ])

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        return self.stages[0](torch.cat(features, dim=1))


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DinoBackbone()


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder()
        self.projector = MultiScaleProjector()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder.encoder(pixel_values))


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers))

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            xs = layer(xs)
            if index + 1 != len(self.layers):
                xs = F.relu(xs)
        return xs


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = nn.Parameter(torch.zeros(embed_dim * 3, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(embed_dim * 3))
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query_key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        batch, length, dim = query_key.shape
        weights = self.in_proj_weight.chunk(3, dim=0)
        biases = self.in_proj_bias.chunk(3, dim=0)

        def heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, length, self.num_heads, dim // self.num_heads).transpose(1, 2)

        output = F.scaled_dot_product_attention(
            heads(F.linear(query_key, weights[0], biases[0])),
            heads(F.linear(query_key, weights[1], biases[1])),
            heads(F.linear(value, weights[2], biases[2])))
        return self.out_proj(output.transpose(1, 2).contiguous().view(batch, length, dim))


class MultiscaleDeformableAttention(nn.Module):
    HEADS = 16
    POINTS = 2

    def __init__(self):
        super().__init__()
        self.sampling_offsets = nn.Linear(HIDDEN_DIM, self.HEADS * self.POINTS * 2)
        self.attention_weights = nn.Linear(HIDDEN_DIM, self.HEADS * self.POINTS)
        self.value_proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.output_proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)

    def forward(self, query: torch.Tensor, reference_points: torch.Tensor, memory: torch.Tensor,
                spatial_shape: Tuple[int, int]) -> torch.Tensor:
        batch, queries, _ = query.shape
        heads, points = self.HEADS, self.POINTS
        head_dim = HIDDEN_DIM // heads
        value = self.value_proj(memory)
        offsets = self.sampling_offsets(query).view(batch, queries, heads, 1, points, 2)
        weights = (self.attention_weights(query).view(batch, queries, heads, points)
                   .softmax(-1).unsqueeze(3))
        centre = reference_points[..., 0:2].unsqueeze(2).unsqueeze(4)
        size = reference_points[..., 2:4].unsqueeze(2).unsqueeze(4)
        locations = centre + offsets / points * size * 0.5

        value = (value.transpose(1, 2).contiguous()
                 .view(batch * heads, head_dim, spatial_shape[0], spatial_shape[1]))
        grid = (locations * 2.0 - 1.0)[:, :, :, 0].transpose(1, 2).flatten(0, 1)
        sampled = F.grid_sample(value, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        weights = weights.transpose(1, 2).reshape(batch * heads, 1, queries, points)
        output = ((sampled * weights).sum(-1)
                  .view(batch, HIDDEN_DIM, queries).transpose(1, 2).contiguous())
        return self.output_proj(output)


class TransformerDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = MultiheadAttention(HIDDEN_DIM, 8)
        self.cross_attn = MultiscaleDeformableAttention()
        self.linear1 = nn.Linear(HIDDEN_DIM, 2048)
        self.linear2 = nn.Linear(2048, HIDDEN_DIM)
        self.norm1 = nn.LayerNorm(HIDDEN_DIM, eps=1e-5)
        self.norm2 = nn.LayerNorm(HIDDEN_DIM, eps=1e-5)
        self.norm3 = nn.LayerNorm(HIDDEN_DIM, eps=1e-5)

    def forward(self, target: torch.Tensor, memory: torch.Tensor, query_position: torch.Tensor,
                reference_points: torch.Tensor, spatial_shape: Tuple[int, int]) -> torch.Tensor:
        target = self.norm1(target + self.self_attn(target + query_position, target))
        target = self.norm2(target + self.cross_attn(
            target + query_position, reference_points, memory, spatial_shape))
        return self.norm3(target + self.linear2(F.relu(self.linear1(target))))


def gen_sineembed_for_position(position: torch.Tensor) -> torch.Tensor:
    dim = HIDDEN_DIM // 2
    dim_t = torch.arange(dim, dtype=position.dtype, device=position.device)
    exponent = torch.div(dim_t, 2, rounding_mode='floor') * 2.0 / dim
    # `10000 ** exponent`, rounded once to the position's dtype.
    dim_t = 10000.0 ** exponent

    def encode(index: int) -> torch.Tensor:
        embedded = position[:, :, index].unsqueeze(-1) * (2.0 * math.pi) / dim_t
        return torch.stack([embedded[..., 0::2].sin(), embedded[..., 1::2].cos()], dim=3).flatten(2, 3)

    return torch.cat([encode(1), encode(0), encode(2), encode(3)], dim=2)


class TransformerDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(TransformerDecoderLayer() for _ in range(DECODER_LAYERS))
        self.norm = nn.LayerNorm(HIDDEN_DIM, eps=1e-5)
        self.ref_point_head = Mlp(HIDDEN_DIM * 2, HIDDEN_DIM, HIDDEN_DIM, 2)

    def forward(self, target: torch.Tensor, memory: torch.Tensor, references: torch.Tensor,
                spatial_shape: Tuple[int, int]) -> torch.Tensor:
        query_position = self.ref_point_head(gen_sineembed_for_position(references))
        reference_points = references.unsqueeze(2)
        output = target
        for layer in self.layers:
            output = layer(output, memory, query_position, reference_points, spatial_shape)
        # [shiori] the last layer's queries only.
        return self.norm(output)


def generate_encoder_output_proposals(memory: torch.Tensor, height: int, width: int):
    # In float32 and cast to the memory's dtype only at the end: in BF16,
    # `x + 0.5` rounds to a whole cell from x = 128 on.
    device = memory.device
    grid_y = torch.linspace(0.0, height - 1, height, dtype=torch.float32, device=device)
    grid_x = torch.linspace(0.0, width - 1, width, dtype=torch.float32, device=device)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing='ij')
    grid = torch.cat([mesh_x.unsqueeze(-1), mesh_y.unsqueeze(-1)], dim=-1)
    scale = torch.tensor([width, height], dtype=torch.float32, device=device).view(1, 1, 2)
    grid = (grid.unsqueeze(0) + 0.5) / scale
    wh = torch.ones_like(grid) * 0.05
    proposals = (torch.cat([grid, wh], dim=-1).reshape(1, height * width, 4)
                 .expand(memory.shape[0], -1, -1))
    valid = ((proposals > 0.01) & (proposals < 0.99)).all(-1, keepdim=True)
    return (memory.masked_fill(~valid, 0.0),
            proposals.masked_fill(~valid, 0.0).to(memory.dtype))


def _reparametrize(delta: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        delta[..., 0:2] * reference[..., 2:4] + reference[..., 0:2],
        delta[..., 2:4].exp() * reference[..., 2:4],
    ], dim=-1)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = TransformerDecoder()
        # One per training group; inference reads the first.
        self.enc_output = nn.ModuleList(nn.Linear(HIDDEN_DIM, HIDDEN_DIM) for _ in range(GROUP_DETR))
        self.enc_output_norm = nn.ModuleList(nn.LayerNorm(HIDDEN_DIM, eps=1e-5) for _ in range(GROUP_DETR))
        self.enc_out_bbox_embed = nn.ModuleList(
            Mlp(HIDDEN_DIM, HIDDEN_DIM, 4, 3) for _ in range(GROUP_DETR))
        self.enc_out_class_embed = nn.ModuleList(
            nn.Linear(HIDDEN_DIM, NUM_CLASSES_WITH_BACKGROUND) for _ in range(GROUP_DETR))

    def forward(self, feature: torch.Tensor, refpoint_embed: torch.Tensor, query_feat: torch.Tensor):
        batch, _, height, width = feature.shape
        memory = feature.flatten(2).transpose(1, 2)
        output_memory, output_proposals = generate_encoder_output_proposals(memory, height, width)
        encoded_memory = self.enc_output_norm[0](self.enc_output[0](output_memory))
        encoder_class = self.enc_out_class_embed[0](encoded_memory)
        topk = encoder_class.max(-1).values.topk(NUM_QUERIES, dim=1).indices
        selected_memory = encoded_memory.gather(1, topk.unsqueeze(-1).expand(-1, -1, HIDDEN_DIM))
        selected_proposals = output_proposals.gather(1, topk.unsqueeze(-1).expand(-1, -1, 4))
        topk_boxes = _reparametrize(self.enc_out_bbox_embed[0](selected_memory), selected_proposals)

        references = _reparametrize(refpoint_embed.unsqueeze(0), topk_boxes)
        target = query_feat.unsqueeze(0).expand(batch, -1, -1)
        hs = self.decoder(target, memory, references, (height, width))
        return hs, references


# ---------------------------------------------------------------------------
# Segmentation head
# ---------------------------------------------------------------------------
class DepthwiseConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = nn.Conv2d(HIDDEN_DIM, HIDDEN_DIM, 3, padding=1, groups=HIDDEN_DIM)
        self.norm = nn.LayerNorm(HIDDEN_DIM, eps=1e-6)
        self.pwconv1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        inner = self.norm(self.dwconv(xs).permute(0, 2, 3, 1))
        return xs + F.gelu(self.pwconv1(inner)).permute(0, 3, 1, 2)


class QueryMlpBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_in = nn.LayerNorm(HIDDEN_DIM, eps=1e-5)
        # layers.1 is the activation, which has no parameters.
        self.layers = nn.ModuleList([
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM * 4), nn.GELU(), nn.Linear(HIDDEN_DIM * 4, HIDDEN_DIM)])

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        return xs + self.layers[2](self.layers[1](self.layers[0](self.norm_in(xs))))


class SegmentationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(DepthwiseConvBlock() for _ in range(DECODER_LAYERS))
        self.spatial_features_proj = nn.Conv2d(HIDDEN_DIM, HIDDEN_DIM, 1)
        self.query_features_block = QueryMlpBlock()
        self.query_features_proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, spatial_features: torch.Tensor, query_features: torch.Tensor,
                image_size: Tuple[int, int]) -> torch.Tensor:
        size = (image_size[0] // 4, image_size[1] // 4)
        spatial_features = F.interpolate(spatial_features, size=size, mode='bilinear', align_corners=False)
        for block in self.blocks:
            spatial_features = block(spatial_features)
        spatial_features = self.spatial_features_proj(spatial_features)
        query_features = self.query_features_proj(self.query_features_block(query_features))
        masks = query_features @ spatial_features.flatten(2)
        return masks.view(spatial_features.shape[0], query_features.shape[1], *size) + self.bias


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class Output(NamedTuple):
    pred_logits: torch.Tensor
    pred_boxes: torch.Tensor
    pred_masks: torch.Tensor


class LayoutModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Joiner is nn.Sequential(backbone, position_embedding), hence the `0`.
        self.backbone = nn.ModuleList([Backbone()])
        self.transformer = Transformer()
        self.segmentation_head = SegmentationHead()
        self.class_embed = nn.Linear(HIDDEN_DIM, NUM_CLASSES_WITH_BACKGROUND)
        self.bbox_embed = Mlp(HIDDEN_DIM, HIDDEN_DIM, 4, 3)
        self.refpoint_embed = nn.Embedding(NUM_QUERIES * GROUP_DETR, 4)
        self.query_feat = nn.Embedding(NUM_QUERIES * GROUP_DETR, HIDDEN_DIM)

    def forward(self, pixel_values: torch.Tensor) -> Output:
        pixel_values = pixel_values.to(self.class_embed.weight.dtype)
        feature = self.backbone[0](pixel_values)
        hs, references = self.transformer(
            feature, self.refpoint_embed.weight[:NUM_QUERIES], self.query_feat.weight[:NUM_QUERIES])
        return Output(
            pred_logits=self.class_embed(hs),
            pred_boxes=_reparametrize(self.bbox_embed(hs), references),
            pred_masks=self.segmentation_head(feature, hs, (RESOLUTION, RESOLUTION)),
        )


# ---------------------------------------------------------------------------
# Image processing (processor.rs)
#
# The checkpoint was trained on letterboxed pages instead of RF-DETR's square
# resize: albumentations 2.0.8's LongestMaxSize(resolution,
# area_for_downscale="image"), then PadIfNeeded to a square with the page
# top-left on white (255), then RF-DETR's Normalize. Predictions map back by one
# scale to a square of the page's long side, cropped to the page.
# ---------------------------------------------------------------------------
TEXT = 0
# The most mask pixels projected to the page in one pass (0.5 GB in BF16).
MASK_ELEMENTS = 1 << 28


@lru_cache(maxsize=32)
def _area_weights(input: int, output: int) -> np.ndarray:
    '''
    cv2.resize's INTER_AREA weights for shrinking an axis of `input` pixels to
    `output`, as an output x input matrix. Follows computeResizeAreaTab in
    OpenCV's imgproc/src/resize.cpp, including its 1e-3 cut-offs.
    '''
    scale = 1.0 / (output / input)
    weights = np.zeros((output, input), dtype=np.float32)
    for dst in range(output):
        row = weights[dst]
        start = dst * scale
        end = start + scale
        cell = min(scale, input - start)
        last = min(math.floor(end), input - 1)
        first = min(math.ceil(start), last)
        if first - start > 1e-3:
            row[first - 1] += np.float32((first - start) / cell)
        if last > first:
            row[first:last] += np.float32(1.0 / cell)
        if end - last > 1e-3:
            row[last] += np.float32(min(end - last, 1.0, cell) / cell)
    return weights


def preprocess(image: np.ndarray, device: torch.device, resolution: int = RESOLUTION) -> torch.Tensor:
    '''An RGB uint8 HxWx3 page as the network's 1x3xRxR input, in float32.'''
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError('cannot segment an empty image')
    pixels = torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1).to(torch.float32)
    # LongestMaxSize scales both sides by one factor and rounds them as
    # Python's round() does.
    scale = resolution / max(height, width)
    resized_height = max(round(height * scale), 1)
    resized_width = max(round(width * scale), 1)
    if (resized_height, resized_width) == (height, width):
        resized = pixels
    elif scale < 1.0:
        # cv2.INTER_AREA, which is separable.
        rows = torch.from_numpy(_area_weights(height, resized_height)).to(device)
        columns = torch.from_numpy(_area_weights(width, resized_width)).to(device)
        resized = rows @ pixels @ columns.transpose(0, 1)
    else:
        # cv2.INTER_LINEAR.
        resized = F.interpolate(pixels.unsqueeze(0), size=(resized_height, resized_width),
                                mode='bilinear', align_corners=False).squeeze(0)
    # cv2.resize returns 8-bit pixels.
    resized = resized.round()

    canvas = torch.full((3, resolution, resolution), 255.0, dtype=torch.float32, device=device)
    canvas[:, :resized_height, :resized_width] = resized
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(3, 1, 1)
    return ((canvas / 255.0 - mean) / std).unsqueeze(0)


def one_label_per_query(queries: List[int], labels: List[int]) -> List[int]:
    '''
    The selections to keep, in their order: one per query, its text if it has
    one, or else its best-scoring class, which the selections, sorted by score,
    list first. RF-DETR keeps every class a query scores above its threshold,
    and this checkpoint's classes are exclusive.
    '''
    chosen = {}
    for index, (query, label) in enumerate(zip(queries, labels)):
        if query not in chosen or label == TEXT:
            chosen[query] = index
    return sorted(chosen.values())


def postprocess(output: Output, image_width: int, image_height: int, thresholds: List[float],
                class_names: List[str], num_select: int, resolution: int = RESOLUTION) -> List[dict]:
    '''
    One detection a query that scores above its class's threshold: its label,
    score, box in page pixels (x0, y0, x1, y1) and mask, cropped to the mask's
    extent on the page (x, y, width, height, pixels as 0/255 bytes, row-major).
    `thresholds` is one per class in the checkpoint's order.
    '''
    for threshold in thresholds:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError('a confidence threshold must be between 0 and 1')
    mask_size = resolution // 4
    assert tuple(output.pred_logits.shape) == (1, NUM_QUERIES, NUM_CLASSES_WITH_BACKGROUND)
    assert tuple(output.pred_boxes.shape) == (1, NUM_QUERIES, 4)
    assert tuple(output.pred_masks.shape) == (1, NUM_QUERIES, mask_size, mask_size)
    # The letterboxed input covers a square of the page's long side.
    square = max(image_width, image_height)

    # PostProcess ranks every query/class pair, including the checkpoint's
    # fifth background logit slot, before applying the caller's thresholds.
    scores, indexes = output.pred_logits.sigmoid().view(1, -1).topk(num_select, dim=1)
    scores, indexes = scores[0], indexes[0]
    query_indexes = torch.div(indexes, NUM_CLASSES_WITH_BACKGROUND, rounding_mode='floor')
    labels = indexes % NUM_CLASSES_WITH_BACKGROUND
    limits = torch.tensor(list(thresholds) + [float('inf')], dtype=torch.float32, device=scores.device)[labels]
    selected = (scores > limits).nonzero().view(-1)
    if selected.numel() == 0:
        return []

    scores = scores[selected]
    labels = labels[selected]
    query_indexes = query_indexes[selected]
    boxes = output.pred_boxes[0][query_indexes]
    centre, half_size = boxes[:, 0:2], boxes[:, 2:4] / 2.0
    boxes = torch.cat([centre - half_size, centre + half_size], dim=1) * float(square)
    masks = output.pred_masks[0][query_indexes]

    floats = torch.cat([scores.unsqueeze(1), boxes], dim=1).float().cpu().numpy()
    label_list = labels.tolist()
    kept = one_label_per_query(query_indexes.tolist(), label_list)

    # RF-DETR defines a mask by bilinearly projecting the native one to the
    # square the input covers and thresholding at zero; the page is its
    # top-left. [shiori] Several masks a pass, as many as MASK_ELEMENTS allows,
    # and their extents read back together: a mask's own result is the same,
    # without a round trip to the GPU for each.
    detections = []
    step = max(1, MASK_ELEMENTS // (square * square))
    for start in range(0, len(kept), step):
        chunk = kept[start:start + step]
        projected = F.interpolate(masks[chunk].unsqueeze(1), size=(square, square), mode='bilinear',
                                  align_corners=False)[:, 0, :image_height, :image_width] > 0
        rows, columns = projected.any(dim=2), projected.any(dim=1)
        extents = torch.stack([
            columns.int().argmax(dim=1), rows.int().argmax(dim=1),
            image_width - columns.flip(1).int().argmax(dim=1),
            image_height - rows.flip(1).int().argmax(dim=1),
            rows.any(dim=1).int(),
        ], dim=1).tolist()
        # Only each mask's own extent leaves the GPU, all of them in one copy.
        boxes = [(x, y, right, bottom) if inked else (0, 0, 0, 0) for x, y, right, bottom, inked in extents]
        crops = torch.cat([projected[at, y:bottom, x:right].reshape(-1)
                           for at, (x, y, right, bottom) in enumerate(boxes)])
        crops = (crops.to(torch.uint8) * 255).cpu().numpy()
        offset = 0
        for index, (x, y, right, bottom) in zip(chunk, boxes):
            size = (right - x) * (bottom - y)
            label = label_list[index]
            detections.append({
                'label': class_names[label] if label < len(class_names) else '__background__',
                'score': float(floats[index, 0]),
                'bbox': [float(value) for value in floats[index, 1:5]],
                'mask': {'x': x, 'y': y, 'width': right - x, 'height': bottom - y,
                         'pixels': crops[offset:offset + size].tobytes()},
            })
            offset += size
    return detections
