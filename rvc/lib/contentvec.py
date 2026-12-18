"""
ContentVec feature extractor implemented in pure PyTorch.

This module replaces the former ``fairseq`` dependency. ContentVec shares the
HuBERT-base architecture, so the network is rebuilt here and the original
fairseq checkpoint (``assets/contentvec/contentvec_base.pt``) is loaded directly, with
its parameter names converted on the fly.

The public interface matches what the RVC pipelines expect:

    features, _ = model.extract_features(source=wav, padding_mask=mask, output_layer=9)
    feats = model.final_proj(features)  # used by RVC v1 models
"""

import logging
import os
from typing import Optional, Tuple

import torch

from rvc.lib.pickle_compat import TOLERANT_PICKLE
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

DEFAULT_CONTENTVEC_PATH = os.path.join("assets", "contentvec", "contentvec_base.pt")
# Older installs stored the same checkpoint here under its original name.
LEGACY_CONTENTVEC_PATH = os.path.join("assets", "hubert", "hubert_base.pt")


def resolve_contentvec_path(model_path: str = DEFAULT_CONTENTVEC_PATH) -> str:
    """Use the legacy location when the default one is missing but the old file exists."""
    if (
        os.path.normpath(model_path) == os.path.normpath(DEFAULT_CONTENTVEC_PATH)
        and not os.path.isfile(model_path)
        and os.path.isfile(LEGACY_CONTENTVEC_PATH)
    ):
        return LEGACY_CONTENTVEC_PATH
    return model_path

# HuBERT-base hyper-parameters
CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)
CONV_DIM = 512
EMBED_DIM = 768
NUM_HEADS = 12
NUM_LAYERS = 12
FFN_DIM = 3072
POS_KERNEL = 128
POS_GROUPS = 16
PROJ_DIM = 256  # output size of final_proj (used by RVC v1 models)


class ConvFeatureExtractor(nn.Module):
    """Seven strided 1D convolutions over the raw waveform (group norm on the first layer)."""

    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 1
        for index, (kernel, stride) in enumerate(zip(CONV_KERNELS, CONV_STRIDES)):
            conv = nn.Conv1d(in_channels, CONV_DIM, kernel, stride=stride, bias=False)
            # Index layout mirrors the fairseq checkpoint: 0=conv, 1=dropout(no-op), 2=norm, 3=act
            if index == 0:
                block = nn.Sequential(
                    conv,
                    nn.Identity(),
                    nn.GroupNorm(CONV_DIM, CONV_DIM, affine=True),
                    nn.GELU(),
                )
            else:
                block = nn.Sequential(conv, nn.Identity(), nn.GELU())
            layers.append(block)
            in_channels = CONV_DIM
        self.conv_layers = nn.ModuleList(layers)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav.unsqueeze(1)  # B x 1 x T
        for layer in self.conv_layers:
            x = layer(x)
        return x  # B x C x T'


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = EMBED_DIM // NUM_HEADS
        self.q_proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.k_proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.v_proj = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.out_proj = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        def split_heads(t):
            return t.view(bsz, seq_len, NUM_HEADS, self.head_dim).transpose(1, 2)

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(bsz, seq_len, EMBED_DIM)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    """Post-layer-norm transformer block, as used by HuBERT-base."""

    def __init__(self):
        super().__init__()
        self.self_attn = SelfAttention()
        self.self_attn_layer_norm = nn.LayerNorm(EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM, FFN_DIM)
        self.fc2 = nn.Linear(FFN_DIM, EMBED_DIM)
        self.final_layer_norm = nn.LayerNorm(EMBED_DIM)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        residual = x
        x = self.self_attn(x, attn_mask)
        x = self.self_attn_layer_norm(residual + x)

        residual = x
        x = self.fc2(F.gelu(self.fc1(x)))
        x = self.final_layer_norm(residual + x)
        return x


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Weight-normalised convolution is stored folded (see convert_fairseq_state_dict)
        self.pos_conv = nn.Sequential(
            nn.Conv1d(
                EMBED_DIM,
                EMBED_DIM,
                POS_KERNEL,
                padding=POS_KERNEL // 2,
                groups=POS_GROUPS,
            )
        )
        self.layer_norm = nn.LayerNorm(EMBED_DIM)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(NUM_LAYERS)])

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        output_layer: int,
    ) -> torch.Tensor:
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        # Positional convolution; SamePad removes the extra trailing frame (kernel is even)
        x_conv = self.pos_conv(x.transpose(1, 2))[..., :-1]
        x = x + F.gelu(x_conv).transpose(1, 2)
        x = self.layer_norm(x)

        attn_mask = None
        if padding_mask is not None:
            # True = position may be attended to
            attn_mask = (~padding_mask)[:, None, None, :]

        # output_layer keeps the RVC feature convention: layer index N gives the output
        # after N+1 transformer blocks, and any value >= NUM_LAYERS runs the full stack.
        for index, layer in enumerate(self.layers):
            x = layer(x, attn_mask)
            if index == output_layer:
                break
        return x


class ContentVec(nn.Module):
    """HuBERT-base network with the ContentVec checkpoint layout."""

    def __init__(self):
        super().__init__()
        self.feature_extractor = ConvFeatureExtractor()
        self.layer_norm = nn.LayerNorm(CONV_DIM)
        self.post_extract_proj = nn.Linear(CONV_DIM, EMBED_DIM)
        self.encoder = Encoder()
        self.final_proj = nn.Linear(EMBED_DIM, PROJ_DIM)

    @staticmethod
    def _downsample_padding_mask(mask: torch.Tensor, num_frames: int) -> torch.Tensor:
        extra = mask.size(1) % num_frames
        if extra > 0:
            mask = mask[:, :-extra]
        ratio = mask.size(1) // num_frames
        mask = mask[:, : ratio * num_frames].view(mask.size(0), num_frames, ratio)
        return mask.all(-1)

    def extract_features(
        self,
        source: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        output_layer: Optional[int] = None,
        **_unused,
    ) -> Tuple[torch.Tensor, None]:
        if output_layer is None:
            output_layer = NUM_LAYERS - 1

        features = self.feature_extractor(source).transpose(1, 2)
        features = self.layer_norm(features)
        if padding_mask is not None:
            padding_mask = self._downsample_padding_mask(padding_mask, features.size(1))
        features = self.post_extract_proj(features)
        x = self.encoder(features, padding_mask, output_layer)
        return x, None

    def infer(self, source, padding_mask=None, output_layer=None):
        """Alias kept so the JIT helpers can call the model like the old fairseq wrapper."""
        feats, _ = self.extract_features(
            source=source, padding_mask=padding_mask, output_layer=output_layer
        )
        if output_layer == 9:
            feats = self.final_proj(feats)
        return feats


def convert_fairseq_state_dict(state: dict) -> dict:
    """Map a fairseq HuBERT/ContentVec state dict onto the ContentVec module layout."""
    converted = {}
    prefix = "encoder.pos_conv.0."
    weight_g = state.get(prefix + "weight_g")
    weight_v = state.get(prefix + "weight_v")
    if weight_g is not None and weight_v is not None:
        # Fold weight normalisation: w = g * v / ||v||, norm taken over every dim except the kernel dim
        norm = weight_v.norm(dim=(0, 1), keepdim=True)
        converted[prefix + "weight"] = weight_g * weight_v / norm
    elif prefix + "weight" in state:
        converted[prefix + "weight"] = state[prefix + "weight"]
    if prefix + "bias" in state:
        converted["encoder.pos_conv.0.bias"] = state[prefix + "bias"]

    wanted_roots = (
        "feature_extractor.",
        "layer_norm.",
        "post_extract_proj.",
        "encoder.",
        "final_proj.",
    )
    for key, value in state.items():
        if key.startswith(prefix):
            continue  # handled above
        if key.startswith(wanted_roots):
            converted[key] = value
    return converted


def load_contentvec(
    model_path: str = DEFAULT_CONTENTVEC_PATH,
    device="cpu",
    is_half: bool = False,
) -> ContentVec:
    """Build the ContentVec network and load weights from a fairseq-format checkpoint."""
    model_path = resolve_contentvec_path(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"ContentVec checkpoint not found: {model_path}. "
            "Run `python rvc/tools/download_models.py` (see docs/INSTALL.md)."
        )

    # The checkpoint was saved by fairseq; the tolerant unpickler skips its fairseq-only objects.
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False,
        pickle_module=TOLERANT_PICKLE,
    )
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    converted = convert_fairseq_state_dict(state)

    model = ContentVec()
    expected = set(model.state_dict().keys())
    missing = expected - set(converted.keys())
    if missing:
        raise RuntimeError(
            f"ContentVec checkpoint is missing {len(missing)} tensors, e.g. {sorted(missing)[:3]}"
        )
    model.load_state_dict({k: converted[k] for k in expected}, strict=True)

    model = model.to(device)
    model = model.half() if is_half and str(device) not in ("cpu", "mps") else model.float()
    model.eval()
    logger.info("Loaded ContentVec from %s", model_path)
    return model
