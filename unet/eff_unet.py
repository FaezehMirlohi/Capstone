"""
EViT-UNet model definition.

Architecture:
- Encoder: EfficientFormerV2 (CNN + Attention blocks) - 4 stages
- Decoder: U-Net with CCA skip connections - 4 upsampling stages
- Optional: FiLM view conditioning after stem

Reference: EfficientFormerV2 (Li et al., 2022)
"""

import copy
import itertools
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


# ============================================================
# Expansion ratios for each stage (EfficientFormerV2-L config)
# ============================================================

expansion_ratios_L = {
    '0': [4, 4, 4, 4, 4],
    '1': [4, 4, 4, 4, 4],
    '2': [4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4],
    '3': [4, 4, 4, 3, 3, 3, 3, 4, 4, 4],
}

expansion_ratios_L_reverse = {
    '3': [4, 4, 4, 4, 4],
    '2': [4, 4, 4, 4, 4],
    '1': [4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4],
    '0': [4, 4, 4, 3, 3, 3, 3, 4, 4, 4],
}


# ============================================================
# FiLM View Conditioner
# ============================================================

class ViewConditioner(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) for view conditioning.
    
    Takes a view label (0 or 1) and produces per-channel scale and shift
    parameters to modulate the feature maps via:
        output = scale * x + shift
    
    Initialized as identity (scale=1, shift=0) so pretrained encoder
    weights are not affected at the start of training.
    
    Parameter cost: num_views * embed_dim * 2 (e.g., 2 * 40 * 2 = 160 params).
    """
    
    def __init__(self, num_views, embed_dim):
        super().__init__()
        self.embed = nn.Embedding(num_views, embed_dim * 2)
        # Initialize as identity transformation
        nn.init.ones_(self.embed.weight[:, :embed_dim])
        nn.init.zeros_(self.embed.weight[:, embed_dim:])

    def forward(self, x, view_label=None):
        """
        Args:
            x: (B, C, H, W) feature tensor
            view_label: (B,) LongTensor with values in [0, num_views)
        """
        params = self.embed(view_label)              # (B, 2C)
        scale, shift = params.chunk(2, dim=1)        # each (B, C)
        scale = scale.unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return x * scale + shift


# ============================================================
# Attention modules
# ============================================================

class Attention4D(nn.Module):
    """4D attention module for transformer blocks in encoder."""
    
    def __init__(self, dim=384, key_dim=32, num_heads=8,
                 attn_ratio=4, resolution=7,
                 act_layer=nn.ReLU, stride=None):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.nh_kd = nh_kd = key_dim * num_heads

        if stride is not None:
            self.resolution = math.ceil(resolution / stride)
            self.stride_conv = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, stride=stride, padding=1, groups=dim),
                nn.BatchNorm2d(dim),
            )
            self.upsample = nn.Upsample(scale_factor=stride, mode='bilinear')
        else:
            self.resolution = resolution
            self.stride_conv = None
            self.upsample = None

        self.N = self.resolution ** 2
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio

        self.q = nn.Sequential(
            nn.Conv2d(dim, num_heads * key_dim, 1),
            nn.BatchNorm2d(num_heads * key_dim),
        )
        self.k = nn.Sequential(
            nn.Conv2d(dim, num_heads * key_dim, 1),
            nn.BatchNorm2d(num_heads * key_dim),
        )
        self.v = nn.Sequential(
            nn.Conv2d(dim, num_heads * self.d, 1),
            nn.BatchNorm2d(num_heads * self.d),
        )
        self.v_local = nn.Sequential(
            nn.Conv2d(num_heads * self.d, num_heads * self.d,
                      kernel_size=3, stride=1, padding=1, groups=num_heads * self.d),
            nn.BatchNorm2d(num_heads * self.d),
        )
        self.talking_head1 = nn.Conv2d(num_heads, num_heads, kernel_size=1)
        self.talking_head2 = nn.Conv2d(num_heads, num_heads, kernel_size=1)

        self.proj = nn.Sequential(
            act_layer(),
            nn.Conv2d(self.dh, dim, 1),
            nn.BatchNorm2d(dim),
        )

        # Attention bias indexing
        points = list(itertools.product(range(self.resolution), range(self.resolution)))
        N = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, len(attention_offsets)))
        self.register_buffer('attention_bias_idxs', torch.LongTensor(idxs).view(N, N))

    @torch.no_grad()
    def train(self, mode=True):
        super().train(mode)
        if mode and hasattr(self, 'ab'):
            del self.ab
        else:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x):
        B, C, H, W = x.shape
        if self.stride_conv is not None:
            x = self.stride_conv(x)

        q = self.q(x).flatten(2).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        k = self.k(x).flatten(2).reshape(B, self.num_heads, -1, self.N)
        v = self.v(x)
        v_local = self.v_local(v)
        v = v.flatten(2).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)

        attn = (q @ k) * self.scale + (
            self.attention_biases[:, self.attention_bias_idxs] if self.training else self.ab
        )
        attn = self.talking_head1(attn)
        attn = attn.softmax(dim=-1)
        attn = self.talking_head2(attn)

        x = (attn @ v).transpose(2, 3).reshape(B, self.dh, self.resolution, self.resolution) + v_local
        if self.upsample is not None:
            x = self.upsample(x)
        return self.proj(x)


class Attention4DDownsample(nn.Module):
    """Attention with downsampling (used in encoder stage transitions)."""
    
    def __init__(self, dim=384, key_dim=16, num_heads=8,
                 attn_ratio=4, resolution=7,
                 out_dim=None, act_layer=None):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.resolution = resolution
        self.d = int(attn_ratio * key_dim)
        self.dh = self.d * num_heads
        self.out_dim = out_dim if out_dim is not None else dim
        self.resolution2 = math.ceil(resolution / 2)
        self.N = resolution ** 2
        self.N2 = self.resolution2 ** 2

        self.q = LGQuery(dim, num_heads * key_dim, resolution, self.resolution2)
        self.k = nn.Sequential(
            nn.Conv2d(dim, num_heads * key_dim, 1),
            nn.BatchNorm2d(num_heads * key_dim),
        )
        self.v = nn.Sequential(
            nn.Conv2d(dim, num_heads * self.d, 1),
            nn.BatchNorm2d(num_heads * self.d),
        )
        self.v_local = nn.Sequential(
            nn.Conv2d(num_heads * self.d, num_heads * self.d,
                      kernel_size=3, stride=2, padding=1, groups=num_heads * self.d),
            nn.BatchNorm2d(num_heads * self.d),
        )
        self.proj = nn.Sequential(
            act_layer(),
            nn.Conv2d(self.dh, self.out_dim, 1),
            nn.BatchNorm2d(self.out_dim),
        )

        # Attention bias indexing
        points = list(itertools.product(range(resolution), range(resolution)))
        points_ = list(itertools.product(range(self.resolution2), range(self.resolution2)))
        attention_offsets = {}
        idxs = []
        for p1 in points_:
            for p2 in points:
                offset = (
                    abs(p1[0] * math.ceil(resolution / self.resolution2) - p2[0]),
                    abs(p1[1] * math.ceil(resolution / self.resolution2) - p2[1]),
                )
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, len(attention_offsets)))
        self.register_buffer('attention_bias_idxs',
                             torch.LongTensor(idxs).view(self.N2, self.N))

    @torch.no_grad()
    def train(self, mode=True):
        super().train(mode)
        if mode and hasattr(self, 'ab'):
            del self.ab
        else:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).flatten(2).reshape(B, self.num_heads, -1, self.N2).permute(0, 1, 3, 2)
        k = self.k(x).flatten(2).reshape(B, self.num_heads, -1, self.N)
        v = self.v(x)
        v_local = self.v_local(v)
        v = v.flatten(2).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)

        attn = (q @ k) * self.scale + (
            self.attention_biases[:, self.attention_bias_idxs] if self.training else self.ab
        )
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(2, 3).reshape(B, self.dh, self.resolution2, self.resolution2) + v_local
        return self.proj(x)


class Attention4DUpsample(nn.Module):
    """Attention with upsampling (used in decoder stage transitions)."""
    
    def __init__(self, dim=384, key_dim=16, num_heads=8,
                 attn_ratio=4, resolution=7, resolution2=7,
                 out_dim=None, act_layer=None):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.resolution = resolution
        self.resolution2 = resolution2
        self.d = int(attn_ratio * key_dim)
        self.dh = self.d * num_heads
        self.out_dim = out_dim if out_dim is not None else dim
        self.N = resolution ** 2
        self.N2 = resolution2 ** 2

        self.q = UpLGQuery(dim, num_heads * key_dim, resolution, resolution2)
        self.k = nn.Sequential(
            nn.Conv2d(dim, num_heads * key_dim, 1),
            nn.BatchNorm2d(num_heads * key_dim),
        )
        self.v = nn.Sequential(
            nn.Conv2d(dim, num_heads * self.d, 1),
            nn.BatchNorm2d(num_heads * self.d),
        )
        self.v_local = nn.Sequential(
            nn.ConvTranspose2d(num_heads * self.d, num_heads * self.d,
                               kernel_size=3, stride=2, padding=1, output_padding=1,
                               groups=num_heads * self.d),
            nn.BatchNorm2d(num_heads * self.d),
        )
        self.proj = nn.Sequential(
            act_layer(),
            nn.Conv2d(self.dh, self.out_dim, 1),
            nn.BatchNorm2d(self.out_dim),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).flatten(2).reshape(B, self.num_heads, -1, self.N2).permute(0, 1, 3, 2)
        k = self.k(x).flatten(2).reshape(B, self.num_heads, -1, self.N)
        v = self.v(x)
        v_local = self.v_local(v)
        v = v.flatten(2).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)

        attn = ((q @ k) * self.scale).softmax(dim=-1)
        x = (attn @ v).transpose(2, 3).reshape(B, self.dh, self.resolution2, self.resolution2) + v_local
        return self.proj(x)


# ============================================================
# Helper modules: stem, merge, query, embed, expand
# ============================================================

def stem(in_chs, out_chs, act_layer=nn.ReLU):
    """Initial 4x downsampling stem."""
    return nn.Sequential(
        nn.Conv2d(in_chs, out_chs // 2, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(out_chs // 2),
        act_layer(),
        nn.Conv2d(out_chs // 2, out_chs, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(out_chs),
        act_layer(),
    )


def merge(in_chs, out_chs, act_layer=nn.ReLU):
    """Final 4x upsampling (mirror of stem)."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_chs, out_chs // 2, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.BatchNorm2d(out_chs // 2),
        act_layer(),
        nn.ConvTranspose2d(out_chs // 2, out_chs, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.BatchNorm2d(out_chs),
        act_layer(),
    )


class LGQuery(nn.Module):
    """Local + global query for downsampling attention."""
    
    def __init__(self, in_dim, out_dim, resolution1, resolution2):
        super().__init__()
        self.resolution1 = resolution1
        self.resolution2 = resolution2
        self.pool = nn.AvgPool2d(1, 2, 0)
        self.local = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, kernel_size=3, stride=2, padding=1, groups=in_dim),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 1),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x):
        q = self.local(x) + self.pool(x)
        return self.proj(q)


class UpLGQuery(nn.Module):
    """Local + global query for upsampling attention."""
    
    def __init__(self, in_dim, out_dim, resolution1, resolution2):
        super().__init__()
        self.resolution1 = resolution1
        self.resolution2 = resolution2
        self.pool = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.local = nn.Sequential(
            nn.ConvTranspose2d(in_dim, in_dim, kernel_size=3, stride=2, padding=1,
                               output_padding=1, groups=in_dim),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 1),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x):
        q = self.local(x) + self.pool(x)
        return self.proj(q)


class Embedding(nn.Module):
    """Patch embedding / downsampling between encoder stages."""
    
    def __init__(self, patch_size=3, stride=2, padding=1,
                 in_chans=3, embed_dim=768, norm_layer=nn.BatchNorm2d,
                 light=False, asub=False, resolution=None,
                 act_layer=nn.ReLU, attn_block=Attention4DDownsample):
        super().__init__()
        self.light = light
        self.asub = asub

        if self.light:
            self.new_proj = nn.Sequential(
                nn.Conv2d(in_chans, in_chans, kernel_size=3, stride=2, padding=1, groups=in_chans),
                nn.BatchNorm2d(in_chans),
                nn.Hardswish(),
                nn.Conv2d(in_chans, embed_dim, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(embed_dim),
            )
            self.skip = nn.Sequential(
                nn.Conv2d(in_chans, embed_dim, kernel_size=1, stride=2, padding=0),
                nn.BatchNorm2d(embed_dim),
            )
        elif self.asub:
            self.attn = attn_block(dim=in_chans, out_dim=embed_dim,
                                   resolution=resolution, act_layer=act_layer)
            patch_size = to_2tuple(patch_size)
            stride = to_2tuple(stride)
            padding = to_2tuple(padding)
            self.conv = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                                  stride=stride, padding=padding)
            self.bn = norm_layer(embed_dim) if norm_layer else nn.Identity()
        else:
            patch_size = to_2tuple(patch_size)
            stride = to_2tuple(stride)
            padding = to_2tuple(padding)
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                                  stride=stride, padding=padding)
            self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        if self.light:
            return self.new_proj(x) + self.skip(x)
        elif self.asub:
            return self.attn(x) + self.bn(self.conv(x))
        else:
            return self.norm(self.proj(x))


class Expanding(nn.Module):
    """Patch expanding / upsampling between decoder stages."""
    
    def __init__(self, patch_size=2, stride=2, padding=1,
                 in_chans=3, embed_dim=768, norm_layer=nn.BatchNorm2d,
                 light=False, asub=False, resolution=None, resolution2=None,
                 act_layer=nn.ReLU, attn_block=Attention4DUpsample):
        super().__init__()
        self.light = light
        self.asub = asub

        if self.light:
            self.new_proj = nn.Sequential(
                nn.ConvTranspose2d(in_chans, in_chans, kernel_size=3, stride=2, padding=1,
                                   output_padding=1, groups=in_chans),
                nn.BatchNorm2d(in_chans),
                nn.Hardswish(),
                nn.Conv2d(in_chans, embed_dim, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(embed_dim),
            )
            self.skip = nn.Sequential(
                nn.ConvTranspose2d(in_chans, embed_dim, kernel_size=3, stride=2,
                                   padding=1, output_padding=1),
                nn.BatchNorm2d(embed_dim),
            )
        elif self.asub:
            self.attn = attn_block(dim=in_chans, out_dim=embed_dim,
                                   resolution=resolution, resolution2=resolution2,
                                   act_layer=act_layer)
            self.conv = nn.ConvTranspose2d(in_chans, embed_dim,
                                           kernel_size=(patch_size, patch_size),
                                           stride=(stride, stride),
                                           padding=(padding, padding), output_padding=1)
            self.bn = norm_layer(embed_dim) if norm_layer else nn.Identity()
        else:
            self.proj = nn.ConvTranspose2d(in_chans, embed_dim,
                                           kernel_size=(patch_size, patch_size),
                                           stride=(stride, stride),
                                           padding=(padding, padding), output_padding=1)
            self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        if self.light:
            return self.new_proj(x) + self.skip(x)
        elif self.asub:
            return self.attn(x) + self.bn(self.conv(x))
        else:
            return self.norm(self.proj(x))


# ============================================================
# MLP and FFN blocks
# ============================================================

class Mlp(nn.Module):
    """MLP with 1x1 convolutions. Input: (B, C, H, W)."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0., mid_conv=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mid_conv = mid_conv
        
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.norm1 = nn.BatchNorm2d(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.norm2 = nn.BatchNorm2d(out_features)
        self.drop = nn.Dropout(drop)
        
        if mid_conv:
            self.mid = nn.Conv2d(hidden_features, hidden_features, kernel_size=3,
                                 stride=1, padding=1, groups=hidden_features)
            self.mid_norm = nn.BatchNorm2d(hidden_features)
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.act(self.norm1(self.fc1(x)))
        if self.mid_conv:
            x = self.act(self.mid_norm(self.mid(x)))
        x = self.drop(x)
        x = self.norm2(self.fc2(x))
        return self.drop(x)


class AttnFFN(nn.Module):
    """Attention + FFN block (transformer-style)."""
    
    def __init__(self, dim, mlp_ratio=4.,
                 act_layer=nn.ReLU, norm_layer=nn.LayerNorm,
                 drop=0., drop_path=0.,
                 use_layer_scale=True, layer_scale_init_value=1e-5,
                 resolution=7, stride=None):
        super().__init__()
        self.token_mixer = Attention4D(dim, resolution=resolution, act_layer=act_layer, stride=stride)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop, mid_conv=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim).unsqueeze(-1).unsqueeze(-1))
            self.layer_scale_2 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim).unsqueeze(-1).unsqueeze(-1))

    def forward(self, x):
        if self.use_layer_scale:
            x = x + self.drop_path(self.layer_scale_1 * self.token_mixer(x))
            x = x + self.drop_path(self.layer_scale_2 * self.mlp(x))
        else:
            x = x + self.drop_path(self.token_mixer(x))
            x = x + self.drop_path(self.mlp(x))
        return x


class FFN(nn.Module):
    """FFN-only block (no attention)."""
    
    def __init__(self, dim, pool_size=3, mlp_ratio=4.,
                 act_layer=nn.GELU, drop=0., drop_path=0.,
                 use_layer_scale=True, layer_scale_init_value=1e-5):
        super().__init__()
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop, mid_conv=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_2 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim).unsqueeze(-1).unsqueeze(-1))

    def forward(self, x):
        if self.use_layer_scale:
            x = x + self.drop_path(self.layer_scale_2 * self.mlp(x))
        else:
            x = x + self.drop_path(self.mlp(x))
        return x


# ============================================================
# Block builders
# ============================================================

def eformer_block(dim, index, layers,
                  pool_size=3, mlp_ratio=4.,
                  act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                  drop_rate=0., drop_path_rate=0.,
                  use_layer_scale=True, layer_scale_init_value=1e-5,
                  vit_num=1, resolution=7, e_ratios=None):
    """Build encoder block: FFN early, AttnFFN in later stages."""
    blocks = []
    for block_idx in range(layers[index]):
        block_dpr = drop_path_rate * (block_idx + sum(layers[:index])) / (sum(layers) - 1)
        block_mlp_ratio = e_ratios[str(index)][block_idx]
        
        # Use attention in last vit_num blocks of stages 2 and 3
        if index >= 2 and block_idx > layers[index] - 1 - vit_num:
            stride = 2 if index == 2 else None
            blocks.append(AttnFFN(
                dim, mlp_ratio=block_mlp_ratio,
                act_layer=act_layer, norm_layer=norm_layer,
                drop=drop_rate, drop_path=block_dpr,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                resolution=resolution, stride=stride,
            ))
        else:
            blocks.append(FFN(
                dim, pool_size=pool_size, mlp_ratio=block_mlp_ratio,
                act_layer=act_layer,
                drop=drop_rate, drop_path=block_dpr,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
            ))
    return nn.Sequential(*blocks)


def eformer_block_up(dim, index, layers,
                     pool_size=3, mlp_ratio=4.,
                     act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                     drop_rate=0., drop_path_rate=0.,
                     use_layer_scale=True, layer_scale_init_value=1e-5,
                     vit_num=1, resolution=7, e_ratios=None):
    """Build decoder block (mirror of encoder block)."""
    blocks = []
    for block_idx in range(layers[index]):
        block_dpr = drop_path_rate * (block_idx + sum(layers[index+1:])) / (sum(layers) - 1)
        block_mlp_ratio = e_ratios[str(index)][block_idx]
        
        # Use attention in last vit_num blocks of stages 0 and 1 (reversed)
        if index <= 1 and block_idx > layers[index] - 1 - vit_num:
            stride = 2 if index == 1 else None
            blocks.append(AttnFFN(
                dim, mlp_ratio=block_mlp_ratio,
                act_layer=act_layer, norm_layer=norm_layer,
                drop=drop_rate, drop_path=block_dpr,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                resolution=resolution, stride=stride,
            ))
        else:
            blocks.append(FFN(
                dim, pool_size=pool_size, mlp_ratio=block_mlp_ratio,
                act_layer=act_layer,
                drop=drop_rate, drop_path=block_dpr,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
            ))
    return nn.Sequential(*blocks)


# ============================================================
# CCA: Channel-wise Cross Attention for skip connections
# ============================================================

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class CCA(nn.Module):
    """Channel-wise Cross Attention for U-Net skip connections."""
    
    def __init__(self, F_g, F_x):
        super().__init__()
        self.mlp_x = nn.Sequential(Flatten(), nn.Linear(F_x, F_x))
        self.mlp_g = nn.Sequential(Flatten(), nn.Linear(F_g, F_x))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # Channel-wise attention: average pool, mix via MLP, sigmoid scale
        avg_pool_x = F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        avg_pool_g = F.avg_pool2d(g, (g.size(2), g.size(3)), stride=(g.size(2), g.size(3)))
        channel_att = (self.mlp_x(avg_pool_x) + self.mlp_g(avg_pool_g)) / 2.0
        scale = torch.sigmoid(channel_att).unsqueeze(2).unsqueeze(3).expand_as(x)
        return self.relu(x * scale)


# ============================================================
# Main model: EViT-UNet
# ============================================================

class Eff_Unet(nn.Module):
    """
    EViT-UNet for BCI segmentation.
    
    Architecture:
        - Stem: 4x downsampling, 1 → embed_dims[0] channels
        - Optional FiLM view conditioner (after stem)
        - Encoder: 4 stages with FFN/AttnFFN blocks + Embedding downsamples
        - Decoder: 4 stages mirror of encoder with CCA skip connections
        - Output: 1x1 conv to num_classes, sigmoid if binary
    
    Args:
        layers: Number of blocks per stage. e.g., [5, 5, 15, 10]
        embed_dims: Channel dims per stage. e.g., [40, 80, 192, 384]
        downsamples: Whether to downsample between each pair of stages.
        vit_num: Number of attention blocks per stage in deeper stages.
        num_classes: Output channels (1 = binary sigmoid; >1 = multiclass).
        num_views: Number of view categories for FiLM (default 2).
    """
    
    def __init__(self, layers, embed_dims=None,
                 mlp_ratios=4, downsamples=None,
                 pool_size=3,
                 norm_layer=nn.BatchNorm2d, act_layer=nn.GELU,
                 num_classes=9,
                 down_patch_size=3, down_stride=2, down_pad=1,
                 drop_rate=0., drop_path_rate=0.,
                 use_layer_scale=True, layer_scale_init_value=1e-5,
                 vit_num=0,
                 resolution=224,
                 e_ratios=expansion_ratios_L,
                 num_views=2,
                 **kwargs):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Stem and FiLM view conditioner
        self.patch_embed = stem(1, embed_dims[0], act_layer=act_layer)
        self.view_cond = ViewConditioner(num_views=num_views, embed_dim=embed_dims[0])
        
        # Output head
        self.up = merge(embed_dims[0], embed_dims[0], act_layer=act_layer)
        self.output = nn.Conv2d(embed_dims[0], num_classes, kernel_size=1, bias=False)
        if self.num_classes == 1:
            self.sig = nn.Sigmoid()
        
        # ============================================================
        # Build encoder (down path)
        # ============================================================
        network_down = []
        res_arr = []
        for i in range(len(layers)):
            res = math.ceil(resolution / (2 ** (i + 2)))
            res_arr.append(res)
            
            stage = eformer_block(
                embed_dims[i], i, layers,
                pool_size=pool_size, mlp_ratio=mlp_ratios,
                act_layer=act_layer, norm_layer=norm_layer,
                drop_rate=drop_rate, drop_path_rate=drop_path_rate,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                resolution=res, vit_num=vit_num,
                e_ratios=e_ratios,
            )
            network_down.append(stage)
            
            # Add downsample between stages (except after last)
            if i >= len(layers) - 1:
                break
            if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                asub = (i >= 2)  # Use attention in downsample for stages 2+
                network_down.append(Embedding(
                    patch_size=down_patch_size, stride=down_stride, padding=down_pad,
                    in_chans=embed_dims[i], embed_dim=embed_dims[i + 1],
                    resolution=res, asub=asub,
                    act_layer=act_layer, norm_layer=norm_layer,
                ))
        self.network_down_layers = nn.ModuleList(network_down)
        
        # ============================================================
        # Build decoder (up path) with CCA skip connections
        # ============================================================
        self.network_up_layers = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        self.coatt = nn.ModuleList()
        
        layers_reverse = layers[::-1]
        embed_dim_reverse = embed_dims[::-1]
        res_arr_reverse = res_arr[::-1]
        
        for i in range(len(layers)):
            # Skip connection conv: concat (skip + decoder) → halve channels
            skip_down_conv = nn.Conv2d(
                in_channels=2 * embed_dim_reverse[i],
                out_channels=embed_dim_reverse[i],
                kernel_size=3, padding=1,
            )
            self.coatt.append(CCA(F_g=embed_dim_reverse[i], F_x=embed_dim_reverse[i]))
            
            # Upsample (skip first iteration)
            if i > 0:
                asub = (i <= 2)
                self.network_up_layers.append(Expanding(
                    patch_size=down_patch_size, stride=down_stride, padding=down_pad,
                    in_chans=embed_dim_reverse[i - 1], embed_dim=embed_dim_reverse[i],
                    resolution=res_arr_reverse[i - 1], resolution2=res_arr_reverse[i],
                    asub=asub,
                    act_layer=act_layer, norm_layer=norm_layer,
                ))
            
            # Decoder stage blocks
            network_up = eformer_block_up(
                embed_dim_reverse[i], i, layers_reverse,
                pool_size=pool_size, mlp_ratio=mlp_ratios,
                act_layer=act_layer, norm_layer=norm_layer,
                drop_rate=drop_rate, drop_path_rate=drop_path_rate,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                resolution=res_arr_reverse[i], vit_num=vit_num,
                e_ratios=expansion_ratios_L_reverse,
            )
            self.network_up_layers.append(network_up)
            self.concat_back_dim.append(skip_down_conv)
        
        # Indices for skip connections
        self.out_indices = [0, 2, 4, 6]
        for i_emb, i_layer in enumerate(self.out_indices):
            if i_emb == 0 and os.environ.get('FORK_LAST3', None):
                layer = nn.Identity()
            else:
                layer = norm_layer(embed_dims[i_emb])
            self.add_module(f'norm{i_layer}', layer)

    # ============================================================
    # Forward
    # ============================================================
    
    def forward_tokens(self, x):
        """Run through encoder, collecting skip features."""
        outs = []
        for idx, block in enumerate(self.network_down_layers):
            x = block(x)
            if idx in self.out_indices:
                norm_layer = getattr(self, f'norm{idx}')
                outs.append(norm_layer(x))
        return x, outs
    
    def forward_features(self, x, view_label=None):
        """Stem + optional FiLM + encoder."""
        x = self.patch_embed(x)
        if view_label is not None:
            x = self.view_cond(x, view_label)
        return self.forward_tokens(x)
    
    def forward_up_features(self, x, x_downsample):
        """Decoder with skip connections."""
        skip_conn = [0, 2, 4, 6]
        x_downsample_reverse = x_downsample[::-1]
        
        for idx, block in enumerate(self.network_up_layers):
            if idx not in skip_conn:
                # Upsample-only step
                x = block(x)
            else:
                skip_idx = skip_conn.index(idx)
                
                if self.num_classes != 1:
                    # Multi-class: use CCA attention on skip
                    skip_x_att = self.coatt[skip_idx](x, x_downsample_reverse[skip_idx])
                    x = torch.cat([x, skip_x_att], 1)
                else:
                    # Binary: direct concat (no CCA)
                    x = torch.cat([x, x_downsample_reverse[skip_idx]], 1)
                
                x = self.concat_back_dim[skip_idx](x)
                x = block(x)
        return x
    
    def forward(self, x, view_label=None):
        """
        Args:
            x: (B, 1, H, W) input image
            view_label: (B,) optional view label for FiLM
        
        Returns:
            (B, num_classes, H, W) segmentation output
        """
        x, x_downsample = self.forward_features(x, view_label)
        x = self.forward_up_features(x, x_downsample)
        x = self.up(x)                  # Upsample back to original resolution
        x = self.output(x)              # 1x1 conv to num_classes
        
        if self.num_classes == 1:
            x = self.sig(x)             # Sigmoid for binary
        return x