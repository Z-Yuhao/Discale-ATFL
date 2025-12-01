# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Block modules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock

import math
import cv2
from PIL import Image

__all__ = ('DFL', 'HGBlock', 'HGStem', 'SPP', 'SPPF', 'C1', 'C2', 'C3', 'C2f', 'C3x', 'C3TR', 'C3Ghost',
           'GhostBottleneck', 'Bottleneck', 'BottleneckCSP', 'Proto', 'RepC3',
           'PathEmbedding', 'PatchMerging', 'PoolBlock', 'PatchReg', 'Fliter', 'Input', 'Calibration', 'ViT', 'Swin',
           "DynamicFrameDecision","KeyFrameSampling")


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).
    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, c, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):  # ch_in, number of protos, number of masks
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.
    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """HG_Block of PPHGNetV2 with 2 convolutions and LightConv.
    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):  # equivalent to SPP(k=(5, 9, 13))
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):  # ch_in, ch_out, number
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):  # ch_in, ch_out, kernel, stride
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False))  # pw-linear
        self.shortcut = nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1,
                                                                            act=False)) if s == 2 else nn.Identity()

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):  # ch_in, ch_out, shortcut, groups, kernels, expand
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLOv5 FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class PathEmbedding(nn.Module):
    def __init__(self, in_chans, embed_dim, hidden_dim, patch_size, patch_way):
        super().__init__()
        if patch_way == "nonoverlaping":
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        elif patch_way == "overlaping":
            self.proj = nn.Sequential(
                nn.Conv2d(in_chans, hidden_dim, kernel_size=3, stride=1,
                          padding=1, bias=False),  # 224x224
                nn.BatchNorm2d(hidden_dim),
                nn.GELU( ),
                nn.Conv2d(hidden_dim, int(hidden_dim*2), kernel_size=3, stride=2,
                          padding=1, bias=False),  # 112x112
                nn.BatchNorm2d(int(hidden_dim*2)),
                nn.GELU( ),
                nn.Conv2d(int(hidden_dim*2), int(hidden_dim*4), kernel_size=3, stride=1,
                          padding=1, bias=False),  # 112x112
                nn.BatchNorm2d(int(hidden_dim*4)),
                nn.GELU( ),
                nn.Conv2d(int(hidden_dim*4), embed_dim, kernel_size=3, stride=2,
                          padding=1, bias=False),  # 56x56
            )
    
    def forward(self, x):
        # B, C, H, W = x.shape
        x = self.proj(x)  # B, C, H, W
        return x
    

class PatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels, merging_way, cpe_per_satge=True, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.cpe_per_satge = cpe_per_satge
        if merging_way == 'conv3_2':
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                norm_layer(out_channels),
            )
        elif merging_way == 'conv2_2':
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, padding=0),
                norm_layer(out_channels),
            )
        elif merging_way == 'conv4_4':
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=4, padding=0),
                norm_layer(out_channels),
            )
        elif merging_way == 'avgpool3_2':
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
                norm_layer(out_channels),
            )
        else:
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                norm_layer(out_channels),
            )
        if self.cpe_per_satge:
            self.pos_embed = nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels)

    def forward(self, x):
        #x: B, C, H ,W
        x = self.proj(x)
        if self.cpe_per_satge:
            x = x + self.pos_embed(x)
        return x
    

class GroupNorm(nn.GroupNorm):
    """
    Group Normalization with 1 group.
    Input: tensor in shape [B, C, H, W]
    """
    def __init__(self, num_channels, **kwargs):
        super().__init__(1, num_channels, **kwargs)


class Pooling(nn.Module):
    """
    Implementation of pooling for PoolFormer
    --pool_size: pooling size
    """
    def __init__(self, pool_size=3):
        super().__init__()
        self.pool = nn.AvgPool2d(
            pool_size, stride=1, padding=pool_size//2, count_include_pad=False)

    def forward(self, x):
        return self.pool(x) - x


class Mlp_conv(nn.Module):
    """
    Implementation of MLP with 1*1 convolutions.
    Input: tensor with shape [B, C, H, W]
    """
    def __init__(self, in_features, hidden_features=None, 
                 out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class PoolBlock(nn.Module):
    # 明确参数顺序：in_chans, out_chans, kernel_size, norm_layer（4个核心参数）
    def __init__(self, in_chans, out_chans, kernel_size, norm_layer):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.kernel_size = kernel_size

        # 核心：把字符串norm_layer（如'BatchNorm2d'）转成可调用的nn模块
        if isinstance(norm_layer, str):
            # 从torch.nn中获取对应的归一化类（支持BatchNorm2d、LayerNorm等）
            self.norm_layer = getattr(torch.nn, norm_layer, torch.nn.BatchNorm2d)
        elif callable(norm_layer):
            # 如果是可调用类（如nn.BatchNorm2d），直接用
            self.norm_layer = norm_layer
        else:
            # 默认用BatchNorm2d，避免类型错误
            self.norm_layer = torch.nn.BatchNorm2d

        # 正常的PoolBlock结构（根据你的原代码调整，确保通道匹配）
        self.conv = torch.nn.Conv2d(
            in_chans, out_chans,
            kernel_size=kernel_size,
            padding=kernel_size//2,  # 保证输入输出尺寸一致
            stride=1
        )
        # 现在norm_layer是可调用类，不会报错
        self.norm = self.norm_layer(out_chans)
        self.act = torch.nn.SiLU()  # 激活函数根据你的原代码调整

    def forward(self, x):
        # 前向传播逻辑（保持你的原逻辑不变）
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class PatchReg(nn.Module):
    # 关键修改：添加*args捕获多余参数，确保不报错
    def __init__(self, in_chans, embed_dim, patch_size, cpe=False, cpe_size=7, *args):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim  # 保持与yaml的32一致
        self.patch_size = patch_size
        self.cpe = cpe  # 保持禁用
        self.cpe_size = cpe_size

        # 忽略多余参数（*args），不做任何处理

        # 以下保持原逻辑不变
        self.conv1 = nn.Conv2d(in_chans, in_chans, kernel_size=1, stride=1)
        self.conv2 = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.sampling_offsets = nn.Sequential(
            nn.AvgPool2d(kernel_size=patch_size, stride=patch_size),
            nn.LeakyReLU(),
            nn.Conv2d(in_chans, 2, kernel_size=1, stride=1)
        )
        self.sampling_scales = nn.Sequential(
            nn.AvgPool2d(kernel_size=patch_size, stride=patch_size),
            nn.LeakyReLU(),
            nn.Conv2d(in_chans, 2, kernel_size=1, stride=1)
        )
        self.conv_cpe = None  # 禁用CPE

    # forward方法保持不变
    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.in_chans, f"输入通道错误：期望{self.in_chans}，实际{C}"

        tokens = self.conv1(x)

        # 坐标网格生成（保持原逻辑，确保设备一致）
        device = x.device
        dtype = x.dtype
        image_reference_w = torch.linspace(-1, 1, W, device=device, dtype=dtype)
        image_reference_h = torch.linspace(-1, 1, H, device=device, dtype=dtype)
        image_reference = torch.stack(torch.meshgrid(image_reference_w, image_reference_h, indexing="ij"), 0)
        image_reference = image_reference.permute(0, 2, 1).unsqueeze(0)
        patch_reference = nn.functional.avg_pool2d(image_reference, kernel_size=self.patch_size)

        patch_num_h, patch_num_w = patch_reference.shape[-2:]
        patch_reference = patch_reference.reshape(1, 2, patch_num_h, 1, patch_num_w, 1)

        base_coords_h = torch.arange(self.patch_size, device=device, dtype=dtype)
        base_coords_h = (base_coords_h * 2 / (H - 1)) - (self.patch_size - 1) / (H - 1)
        base_coords_w = torch.arange(self.patch_size, device=device, dtype=dtype)
        base_coords_w = (base_coords_w * 2 / (W - 1)) - (self.patch_size - 1) / (W - 1)

        expanded_base_coords_h = base_coords_h.unsqueeze(0).repeat(patch_num_h, 1)
        expanded_base_coords_w = base_coords_w.unsqueeze(0).repeat(patch_num_w, 1)
        expanded_base_coords_h = expanded_base_coords_h.reshape(-1)
        expanded_base_coords_w = expanded_base_coords_w.reshape(-1)

        self_coords = torch.stack(torch.meshgrid(expanded_base_coords_w, expanded_base_coords_h, indexing="ij"), 0)
        self_coords = self_coords.permute(0, 2, 1).reshape(1, 2, patch_num_h, self.patch_size, patch_num_w,
                                                           self.patch_size)

        base_coords = (patch_reference + self_coords)
        coords = base_coords.repeat(B, 1, 1, 1, 1, 1)

        sampling_offsets = self.sampling_offsets(x)
        sampling_offsets = sampling_offsets.reshape(B, 2, patch_num_h, patch_num_w)
        sampling_offsets[:, 0, ...] /= (W // self.patch_size)
        sampling_offsets[:, 1, ...] /= (H // self.patch_size)

        sampling_scales = self.sampling_scales(x)
        sampling_scales = sampling_scales.reshape(B, 2, patch_num_h, patch_num_w)

        coords = coords + self_coords * sampling_scales[:, :, :, None, :, None] + sampling_offsets[
            :, :, :, None, :, None]
        # 原错误代码（硬编码 H=450, W=800）
        sample_coords = coords.permute(0, 2, 3, 4, 5, 1).reshape(B, H, W, 2)

        tokens_selected = F.grid_sample(tokens, grid=sample_coords, padding_mode='zeros', align_corners=True).reshape(B,
                                                                                                                      self.in_chans,
                                                                                                                      H,
                                                                                                                      W)

        tokens = self.conv2(tokens_selected)
        return tokens


class Input(nn.Module):
    def __init__(self, in_chans):
        super().__init__()
        
    def forward(self, x):
        
        return x


class DEPTHWISECONV(nn.Module):
    def __init__(self,in_ch,out_ch):
        super(DEPTHWISECONV, self).__init__()
        self.depth_conv = nn.Conv2d(in_channels=in_ch,
                                    out_channels=in_ch,
                                    kernel_size=3,
                                    stride=2,
                                    padding=1,
                                    groups=in_ch)
        self.point_conv = Conv(in_ch, out_ch, k=1, s=1, g=1, act=nn.ReLU())
        
    def forward(self,input):
        out = self.depth_conv(input)
        out = self.point_conv(out)
        
        return out


class Fliter(nn.Module):
    def __init__(self, in_chans, out_chans):
        super().__init__()
        self.threshold = nn.Parameter(torch.ones((1,in_chans,640,640)), requires_grad=True)
        self.linear1 = nn.Conv2d(in_chans,in_chans,kernel_size=1,stride=1,groups=in_chans,padding=0)
        self.activate = nn.Sigmoid()
        self.linear2 = nn.Conv2d(in_chans,in_chans,kernel_size=1,stride=1,padding=0)
        # self.linear = Conv(in_chans, out_chans, k=1, s=1, g=1, act=nn.ReLU())
        # self.activate = DEPTHWISECONV(in_chans, out_chans)
        # self.Clahe = Clahe()
        
    def forward(self, x):
        # x = self.Clahe(x)
        B,C,H,W = x.shape
        weight = self.threshold.repeat(B,1,1,1)
        m = nn.AdaptiveMaxPool2d((H,W))
        #weight = self.activate(self.linear1(m(weight)))
        weight = m(weight)
        fea = x.clone().to(torch.float32)
        fft_2 = torch.fft.fft2(fea, dim=(-2, -1))
        fft_3 = torch.fft.fft(fft_2, dim=-3)
        fliter = fft_3 * weight
        ifft_3 = torch.fft.ifft(fliter, dim=-3)
        ifft_2 = torch.fft.ifft2(ifft_3, dim=(-2, -1))
        noise = ifft_2.real
        output = x - noise.to(x.dtype)
        output = self.linear2(output)
        
        # from torchvision.utils import save_image
        # global num_id
        # num_id += 1
        # save_name = 'save_filter/' + str(num_id) + '.jpg'
        # # save_image((output-output.min()), save_name)
        # save_image(output, save_name)
        #output = self.activate(output)
        
        # draw_attn(output, 'result.jpg')
        
        return output


class Calibration(nn.Module):
    def __init__(self, in_chans, weight_chans):
        super().__init__()
        self.layer = nn.Conv2d(weight_chans, in_chans, kernel_size=1, stride=1)
        
    def forward(self, x):
        if isinstance(x, list):
            B,C,H,W = x[0].shape
            m = nn.AdaptiveMaxPool2d((H,W))
            weight = self.layer(m(x[1]))
            # out = x[0] + x[0] * weight
            out = x[0] * weight
            # if H == 80:
            #     save_name = str(H) + '.jpg'
            #     draw_attn(out, save_name)
            return out
        else:
            return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()  # 默认是GELU激活函数
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
 
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class ViT(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.norm1 = norm_layer(dim)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)
        self.drop_path = nn.DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        
    def forward(self, x):
        B, C, H, W = x.shape
        y = x.reshape(B, C, -1).permute(0,2,1)
        y = self.norm1(y)
        N = H * W
        qkv = self.qkv(y).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        z = (attn @ v).transpose(1, 2).reshape(B, N, C)
        z = self.proj(z)
        z = self.proj_drop(z)
        x = y + self.drop_path(z)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        x = x.reshape(B, H, W, C).permute(0,3,1,2)         
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class WindowAttention(nn.Module):
    """ Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        torch.nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """ Forward function.
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        
        if attn.dtype != v.dtype:
            attn = attn.half()
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    
class SwinTransformerBlock(nn.Module):
    """ Swin Transformer Block.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=tuple((self.window_size,self.window_size)), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = nn.DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.H = None
        self.W = None

    def forward(self, x, mask_matrix):
        """ Forward function.
        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
            mask_matrix: Attention mask for cyclic shift.
        """
        B, L, C = x.shape
        H, W = self.H, self.W
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # pad feature maps to multiples of window size
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x
    
class Swin(nn.Module):
    """ A basic Swin Transformer layer for one stage.
    Args:
        dim (int): Number of feature channels
        depth (int): Depths of this stage.
        num_heads (int): Number of attention head.
        window_size (int): Local window size. Default: 7.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        """ Forward function.
        Args:
            x: Input feature, tensor size (B, H*W, C).
            H, W: Spatial resolution of the input feature.
        """

        # calculate attention mask for SW-MSA
        B, C, H, W = x.shape
        x = x.permute(0,2,3,1).reshape(B, -1 ,C)
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)  # 1 Hp Wp 1
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        for blk in self.blocks:
            blk.H, blk.W = H, W
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, attn_mask)
            else:
                x = blk(x, attn_mask)
        if self.downsample is not None:
            x_down = self.downsample(x, H, W)
            Wh, Ww = (H + 1) // 2, (W + 1) // 2
            return x, H, W, x_down, Wh, Ww
        else:
            x = x.reshape(B, H, W, C).permute(0,3,1,2)
            return x
    

import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import transforms


class DynamicFrameDecision(nn.Module):
    """
    动态帧长决策模块：根据运动速度和背景复杂度自适应调整输入子序列长度T
    输入：连续帧序列 (B, T_max, 3, H, W)  # B=批次, T_max=最大可能帧长
    输出：动态筛选后的帧序列 (B, T, 3, H, W)  # T为决策后的帧长（min_T ≤ T ≤ max_T）
    """

    def __init__(self, min_T=2, max_T=7, speed_thresh=[0.2, 0.5], entropy_thresh=[1.0, 2.0]):
        super().__init__()
        self.min_T = min_T
        self.max_T = max_T
        self.speed_thresh = speed_thresh  # [低速阈值, 高速阈值]
        self.entropy_thresh = entropy_thresh  # [低复杂度阈值, 高复杂度阈值]
        self.to_gray = transforms.Grayscale()  # 转为灰度图用于计算特征

    def calculate_motion_speed(self, frames):
        """计算帧间运动速度（基于Sobel梯度模值均值）"""
        B, T, C, H, W = frames.shape
        speed = torch.zeros(B, device=frames.device)  # 输出维度保持 (B,)，无变化

        # 关键修复：若T≤1（无相邻帧），直接返回速度0，避免除以零
        if T <= 1:
            return speed  # 全部样本速度设为0，维度不变

        # 转为灰度图 (B, T, 1, H, W) → (B*T, 1, H, W)，原维度逻辑不变
        gray_frames = self.to_gray(frames.reshape(-1, C, H, W)).reshape(B, T, 1, H, W)

        for b in range(B):
            grad_sum = 0.0
            # 计算相邻帧的梯度变化（仅当T≥2时执行）
            for t in range(T - 1):
                frame_curr = gray_frames[b, t].squeeze().cpu().numpy()  # (H, W)，原维度不变
                frame_next = gray_frames[b, t + 1].squeeze().cpu().numpy()  # (H, W)，原维度不变

                # 计算Sobel梯度（检测边缘变化，反映运动）
                # --------------- 仅修改以下2处，补全类型转换和数值范围处理 ---------------
                # 1. 统一转换为 float32（满足Sobel对ktype的要求），原代码只处理了frame_curr，遗漏了frame_next
                frame_curr = frame_curr.astype(np.float32)
                frame_next = frame_next.astype(np.float32)  # 关键修复：给frame_next补全类型转换

                # 2. 可选但推荐：归一化到 [0, 255]（避免灰度图取值范围异常导致梯度计算不准）
                # 不改变维度，仅优化数值稳定性
                frame_curr = (frame_curr - frame_curr.min()) / (frame_curr.max() - frame_curr.min() + 1e-8) * 255
                frame_next = (frame_next - frame_next.min()) / (frame_next.max() - frame_next.min() + 1e-8) * 255
                # ------------------------------------------------------------------------

                grad_curr = cv2.Sobel(frame_curr, cv2.CV_64F, 1, 1, ksize=3)  # 原参数不变
                grad_next = cv2.Sobel(frame_next, cv2.CV_64F, 1, 1, ksize=3)  # 现在frame_next是float32，满足要求

                # 梯度模值差的均值（越大表示运动越剧烈），原计算逻辑不变
                grad_diff = np.abs(grad_curr - grad_next).mean()
                grad_sum += grad_diff

            # 此时T≥2，分母T-1≥1，无除以零风险，原平均逻辑不变
            speed[b] = grad_sum / (T - 1)  # 输出维度保持 (B,)
        return speed  # 最终输出维度 (B,)，与原代码完全一致

    def calculate_bg_entropy(self, frames):
        """计算背景复杂度（基于灰度熵）"""
        B, T, C, H, W = frames.shape
        entropy = torch.zeros(B, device=frames.device)  # 每个样本的平均背景熵

        # 若T≤1，直接计算单帧熵
        if T <= 1:
            gray_frames = self.to_gray(frames.reshape(-1, C, H, W)).reshape(B, T, 1, H, W)
            for b in range(B):
                frame = gray_frames[b, 0].squeeze().cpu().numpy()
                frame = (frame / 255.0 * 255).astype(np.uint8)
                hist, _ = np.histogram(frame, bins=256, range=(0, 255))
                hist = hist / (H * W)
                hist = hist[hist > 0]
                frame_entropy = -np.sum(hist * np.log2(hist))
                entropy[b] = frame_entropy
            return entropy

        # T≥2时，计算多帧平均熵（原有逻辑）
        gray_frames = self.to_gray(frames.reshape(-1, C, H, W)).reshape(B, T, 1, H, W)
        for b in range(B):
            entropy_sum = 0.0
            for t in range(T):
                frame = gray_frames[b, t].squeeze().cpu().numpy()
                frame = (frame / 255.0 * 255).astype(np.uint8)
                hist, _ = np.histogram(frame, bins=256, range=(0, 255))
                hist = hist / (H * W)
                hist = hist[hist > 0]
                frame_entropy = -np.sum(hist * np.log2(hist))
                entropy_sum += frame_entropy
            entropy[b] = entropy_sum / T  # 平均背景熵
        return entropy

    def decide_T(self, speed, entropy):
        """根据运动速度和背景熵决策帧长T"""
        B = speed.shape[0]
        T_list = []
        for b in range(B):
            v = speed[b].item()
            e = entropy[b].item()

            # 基于双阈值决策T（运动优先原则）
            if v > self.speed_thresh[1]:  # 高速场景
                if e > self.entropy_thresh[1]:
                    T = 4
                elif e > self.entropy_thresh[0]:
                    T = 3
                else:
                    T = 2
            elif v < self.speed_thresh[0]:  # 低速场景
                if e > self.entropy_thresh[1]:
                    T = 7
                elif e > self.entropy_thresh[0]:
                    T = 5
                else:
                    T = 4
            else:  # 中速场景
                if e > self.entropy_thresh[1]:
                    T = 5
                elif e > self.entropy_thresh[0]:
                    T = 4
                else:
                    T = 3

            # 确保T在[min_T, max_T]范围内
            T = max(self.min_T, min(T, self.max_T))
            T_list.append(T)
        return T_list

    def forward(self, x):
        """
        x: 输入帧序列 (B, T_max, 3, H, W)
        返回: 按决策T截取的帧序列 (B, T, 3, H, W)，T为动态决策结果
        """
        B, T_max, C, H, W = x.shape

        # 1. 计算运动速度和背景熵
        speed = self.calculate_motion_speed(x)
        entropy = self.calculate_bg_entropy(x)

        # 2. 决策每个样本的最优T
        T_list = self.decide_T(speed, entropy)

        # 3. 按T截取帧序列（取前T帧，实际可优化为取信息最丰富的T帧）
        # 注：此处简化为取前T帧，完整实现需结合KeyFrameSampling模块
        outputs = []
        for b in range(B):
            T = T_list[b]
            outputs.append(x[b, :T, ...])  # 截取前T帧

        # 用0填充使批次内帧长一致（实际训练中可配合掩码处理变长输入）
        max_T_in_batch = max(T_list)
        padded_outputs = []
        for out in outputs:
            pad_length = max_T_in_batch - out.shape[0]
            if pad_length > 0:
                pad = torch.zeros(pad_length, C, H, W, device=out.device)
                out = torch.cat([out, pad], dim=0)
            padded_outputs.append(out)

        return torch.stack(padded_outputs, dim=0)  # (B, max_T_in_batch, 3, H, W)


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class KeyFrameSampling(nn.Module):
    """
    关键帧采样模块：从动态帧长决策后的T帧中筛选S帧（S=⌊T/2⌋）关键帧
    输入：动态帧序列 (B, T, 3, H, W)  # B=批次, T=动态决策后的帧长
    输出：筛选后的关键帧序列 (B, S, 3, H, W)  # S=⌊T/2⌋，不足时填充
    """

    def __init__(self, motion_weight=0.6, snr_weight=0.4):
        super().__init__()
        self.motion_weight = motion_weight  # 运动变化分权重
        self.snr_weight = snr_weight  # 信噪比得分权重
        self.gaussian_kernel = self._create_gaussian_kernel(3)  # 3x3高斯核用于噪声估计

    def _create_gaussian_kernel(self, kernel_size=3):
        """创建高斯核用于模糊图像（估计噪声）"""
        kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32)
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, kernel_size, kernel_size)  # 适配卷积格式 (out_ch, in_ch, kH, kW)

    def calculate_motion_score(self, frames):
        """计算帧的运动变化分（相邻帧差异越大，得分越高）"""
        B, T, C, H, W = frames.shape
        motion_scores = torch.zeros(B, T, device=frames.device)  # (B, T)

        # 转为灰度图简化计算 (B, T, 3, H, W) → (B, T, 1, H, W)
        gray_frames = frames.mean(dim=2, keepdim=True)  # 简单灰度化（替代RGB→Gray）

        for b in range(B):
            # 第一帧无前序帧，运动得分为0
            motion_scores[b, 0] = 0.0

            # 计算与前一帧的差异
            for t in range(1, T):
                prev = gray_frames[b, t - 1]  # (1, H, W)
                curr = gray_frames[b, t]  # (1, H, W)
                diff = torch.abs(curr - prev).mean()  # 平均像素差异
                motion_scores[b, t] = diff

        # 归一化到[0,1]
        return F.normalize(motion_scores, dim=1, p=2)

    def calculate_snr_score(self, frames):
        """计算帧的信噪比得分（越清晰，得分越高）"""
        B, T, C, H, W = frames.shape
        snr_scores = torch.zeros(B, T, device=frames.device)  # (B, T)，原维度不变

        # 转为灰度图 (B*T, 1, H, W)，原逻辑不变（mean(dim=2)按通道求平均转灰度）
        gray_frames = frames.mean(dim=2).view(-1, 1, H, W)  # (B*T, 1, H, W)，dtype继承自frames

        # 高斯模糊估计噪声：关键修改——让kernel的dtype和输入gray_frames完全对齐
        # 原代码仅对齐了device，补充dtype对齐（解决HalfTensor/FloatTensor冲突）
        kernel = self.gaussian_kernel.to(dtype=gray_frames.dtype, device=frames.device)

        # 模糊图像（信号）：原卷积逻辑不变，维度保持 (B*T, 1, H, W)
        blurred = F.conv2d(gray_frames, kernel, padding=1, groups=1)
        noise = gray_frames - blurred  # 噪声估计，原逻辑不变

        # 计算每帧的SNR：信号方差 / 噪声方差，原计算逻辑不变
        signal_var = blurred.var(dim=(1, 2, 3)) + 1e-8  # 信号方差 (B*T,)
        noise_var = noise.var(dim=(1, 2, 3)) + 1e-8  # 噪声方差 (B*T,)
        snr = signal_var / noise_var  # (B*T,)

        # 重塑为(B, T)并归一化，原输出逻辑不变
        snr_scores = snr.view(B, T)
        return F.normalize(snr_scores, dim=1, p=2)  # 输出维度 (B, T)，与原代码一致

    def forward(self, x):
        """
        x: 输入帧序列 (B, T, 3, H, W)
        返回: 筛选后的关键帧序列 (B, S, 3, H, W)，S=⌊T/2⌋
        """
        B, T, C, H, W = x.shape

        # 1. 计算运动得分和SNR得分
        motion_scores = self.calculate_motion_score(x)  # (B, T)
        snr_scores = self.calculate_snr_score(x)  # (B, T)

        # 2. 计算综合得分
        total_scores = self.motion_weight * motion_scores + self.snr_weight * snr_scores  # (B, T)

        # 3. 筛选关键帧（取综合得分最高的S帧，S=⌊T/2⌋）
        keyframes_list = []
        for b in range(B):
            T_b = T  # 当前样本的帧长（动态决策后的T）
            S_b = max(1, T_b // 2)  # 关键帧数（至少1帧）

            # 获取当前样本的得分并排序
            scores = total_scores[b]  # (T_b,)
            top_indices = torch.topk(scores, k=S_b, dim=0).indices  # 得分最高的S_b个帧索引
            top_indices = torch.sort(top_indices)[0]  # 按时间顺序排序（保持时序性）

            # 提取关键帧
            keyframes = x[b, top_indices]  # (S_b, 3, H, W)
            keyframes_list.append(keyframes)

        # 4. 批次内填充（确保所有样本的关键帧数一致，用最后一帧填充）
        max_S = max([k.shape[0] for k in keyframes_list])
        padded_keyframes = []
        for kf in keyframes_list:
            S = kf.shape[0]
            if S < max_S:
                pad_length = max_S - S
                pad = kf[-1:].repeat(pad_length, 1, 1, 1)  # 复制最后一帧填充
                kf = torch.cat([kf, pad], dim=0)
            padded_keyframes.append(kf)

        return torch.stack(padded_keyframes, dim=0)  # (B, max_S, 3, H, W)


import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F

class VisFeatureEnhance(nn.Module):
    """
    修正后的可见光特征增强模块：必须传入输入通道数channel
    输入：(B, C, H, W)，C=channel
    输出：(B, C, H, W)
    """


    def __init__(self,
               channel,  # 第1个参数：上游输出通道数（正整数，必填）
               channel_attention=True,  # 第2个参数：通道注意力开关（bool）
               spatial_attention=True,  # 第3个参数：空间注意力开关（bool）
               edge_kernel=3):  # 第4个参数：边缘卷积核大小（正整数，默认3）
        super().__init__()
        # 校验channel有效性（避免0或None）
        assert isinstance(channel, int) and channel > 0, f"channel必须是正整数，当前为{channel}"
        self.channel = channel
        self.channel_attention = channel_attention
        self.spatial_attention = spatial_attention

        # 1. 通道注意力（SE变体）
        if self.channel_attention:
            # 确保channel//4为正整数（避免通道数不足）
            reduce_dim = max(1, self.channel // 4)  # 最小降维到1通道
            self.ca = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),  # (B, C, 1, 1)
                nn.Conv2d(self.channel, reduce_dim, kernel_size=1, bias=False),  # 降维
                nn.ReLU(inplace=True),
                nn.Conv2d(reduce_dim, self.channel, kernel_size=1, bias=False),  # 升维
                nn.Sigmoid()
            )

        # 2. 空间注意力
        if self.spatial_attention:
            self.sa = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),  # 融合均值+最大值
                nn.Sigmoid()
            )

        # 3. 拉普拉斯边缘补偿（固定权重）
        self.edge_conv = nn.Conv2d(
            self.channel, self.channel,
            kernel_size=edge_kernel,
            padding=edge_kernel//2,
            groups=self.channel,  # 深度可分离卷积
            bias=False
        )
        # 初始化拉普拉斯核（3x3，固定不训练）
        laplacian = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32)
        laplacian = laplacian.repeat(self.channel, 1, 1, 1)  # (C, 1, 3, 3)
        self.edge_conv.weight = nn.Parameter(laplacian, requires_grad=False)

    def forward(self, x):
        residual = x
        # 通道注意力
        if self.channel_attention:
            ca_weight = self.ca(x)
            x = x * ca_weight
        # 空间注意力
        if self.spatial_attention:
            avg_out = torch.mean(x, dim=1, keepdim=True)
            max_out, _ = torch.max(x, dim=1, keepdim=True)
            sa_input = torch.cat([avg_out, max_out], dim=1)
            sa_weight = self.sa(sa_input)
            x = x * sa_weight
        # 边缘补偿
        edge_feature = self.edge_conv(residual)
        x = x + 0.2 * edge_feature  # 残差融合
        return x


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DynamicFreqFilter(nn.Module):
    """
    动态频率滤波模块：在频域中根据帧信噪比（SNR）自适应调整滤波带宽
    - 低SNR帧（噪声多，如雨天/眩光）：收紧带宽，抑制高频噪声
    - 高SNR帧（清晰帧）：放宽带宽，保留目标高频特征（如边缘、纹理）
    输入：关键帧特征 (B, S, C, H, W)  # B=批次, S=关键帧数, C=通道数, H/W=特征尺寸
    输出：滤波后特征 (B, S, C, H, W)
    """

    def __init__(self, channel,  # 输入特征通道数（必填，与上游输出匹配）
                 snr_thresh=1.0,  # SNR阈值（低于此值判定为低质帧）
                 freq_band_low=0.2,  # 低SNR时的滤波带宽（0~1，越小抑制越强）
                 freq_band_high=0.8):  # 高SNR时的滤波带宽（0~1，越大保留越多）
        super().__init__()
        # 参数校验
        assert isinstance(channel, int) and channel > 0, f"channel必须为正整数，当前为{channel}"
        assert 0 < freq_band_low < freq_band_high < 1, "带宽参数需满足0 < low < high < 1"

        self.channel = channel
        self.snr_thresh = snr_thresh
        self.freq_band_low = freq_band_low
        self.freq_band_high = freq_band_high

        # 高斯核用于估计信号（模糊特征）和噪声（原特征-模糊特征）
        self.gaussian_kernel = self._create_gaussian_kernel(kernel_size=5)  # 5x5核

    def _create_gaussian_kernel(self, kernel_size=5, sigma=1.0):
        """创建2D高斯核，用于噪声估计"""
        # 生成1D高斯分布
        kernel_1d = torch.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size, dtype=torch.float32)
        kernel_1d = torch.exp(-0.5 * (kernel_1d / sigma) ** 2)
        kernel_1d /= kernel_1d.sum()  # 归一化
        # 扩展为2D核
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        return kernel_2d.view(1, 1, kernel_size, kernel_size)  # 适配卷积格式 (out_ch, in_ch, kH, kW)

    def calculate_snr(self, x):
        """计算每个关键帧的信噪比（SNR）：信号方差 / 噪声方差"""
        B, S, C, H, W = x.shape

        # 转为单通道特征（通道均值）用于SNR计算：(B,S,C,H,W) → (B*S,1,H,W)
        gray_feat = x.mean(dim=2).view(-1, 1, H, W)  # 通道维度压缩，dtype与x一致

        # 高斯模糊获取"信号"（假设模糊后保留目标主体，滤除高频噪声）
        # ---------------- 仅修改这一行：补充dtype对齐 ----------------
        kernel = self.gaussian_kernel.to(dtype=gray_feat.dtype, device=x.device)
        # -------------------------------------------------------------
        blurred = F.conv2d(gray_feat, kernel, padding=kernel.shape[-1] // 2, groups=1)
        noise = gray_feat - blurred  # 噪声估计（原特征 - 信号）

        # 计算方差（避免除零）
        signal_var = blurred.var(dim=(1, 2, 3)) + 1e-8  # (B*S,)
        noise_var = noise.var(dim=(1, 2, 3)) + 1e-8
        snr = signal_var / noise_var  # SNR值越大，帧质量越好

        return snr.view(B, S)  # 重塑为(B, S)，对应每个关键帧的SNR

    def _get_freq_mask(self, H, W, snr, device):
        """生成频域掩码：低频保留，高频根据SNR动态抑制"""
        # 1. 生成频率坐标（将低频移到中心）
        u = torch.linspace(-0.5, 0.5, H, device=device)  # 归一化频率（-0.5~0.5）
        v = torch.linspace(-0.5, 0.5, W, device=device)
        u_grid, v_grid = torch.meshgrid(u, v, indexing='ij')  # (H, W)
        freq_dist = torch.sqrt(u_grid ** 2 + v_grid ** 2)  # 每个频率点到中心的距离

        # 2. 动态确定截止频率（关键修改！必须用torch.tensor包装0.5，并指定device）
        max_freq = torch.sqrt(torch.tensor(0.5, dtype=torch.float32, device=device))  # 正确写法
        if snr < self.snr_thresh:
            cutoff = self.freq_band_low * max_freq
        else:
            cutoff = self.freq_band_high * max_freq

        # 3. 生成高斯型掩码
        mask = torch.exp(-(freq_dist / cutoff) ** 2)
        return mask.unsqueeze(0).unsqueeze(0)  # 扩展为(1,1,H,W)

    def forward(self, x):
        """
        适配4维输入（B,C,H,W）：先补S=1维度→按5维处理→输出去S维度
        x: 输入特征 (B, C, H, W) → 补维后 (B, 1, C, H, W)
        返回: 频域滤波后特征 (B, C, H, W) → 去维后 (B, C, H, W)
        """
        # 关键修改1：给4维输入补一个S=1的时序维度，变成5维（适配模块原有逻辑）
        if x.dim() == 4:
            x = x.unsqueeze(1)  # (B,C,H,W) → (B, 1, C, H, W)，S=1（单帧）

        # 以下是原有逻辑，仅修改FFT相关的精度转换
        B, S, C, H, W = x.shape  # 现在能正常解包5个维度（S=1）
        device = x.device
        output = []

        # 1. 计算每个关键帧的SNR（此时S=1，每个批次只算1个SNR）
        snr_map = self.calculate_snr(x)  # (B, S) → (B, 1)

        # 2. 逐帧处理频域滤波（S=1，循环1次）
        for b in range(B):
            batch_feat = x[b]  # (S, C, H, W) → (1, C, H, W)
            batch_snr = snr_map[b]  # (S,) → (1,)
            filtered_batch = []

            for s in range(S):
                frame = batch_feat[s].unsqueeze(0)  # (C,H,W) → (1,C,H,W)
                snr = batch_snr[s].item()

                # 3. 空间域→频域（核心修改：临时转float32避开cuFFT限制）
                orig_dtype = frame.dtype  # 保存原精度（float16/32）
                frame_float32 = frame.to(torch.float32)  # 转float32（支持80x80维度）
                freq = torch.fft.fft2(frame_float32, dim=(-2, -1))  # 原参数不变（第1485行）
                freq_shifted = torch.fft.fftshift(freq)

                # 4. 生成并应用频域掩码（原有逻辑完全不变）
                mask = self._get_freq_mask(H, W, snr, device)  # (1,1,H,W)
                mask = mask.repeat(1, C, 1, 1)  # (1,C,H,W)
                freq_filtered = freq_shifted * mask

                # 5. 频域→空间域（核心修改：逆FFT后转回原精度）
                freq_ishifted = torch.fft.ifftshift(freq_filtered)
                frame_filtered = torch.fft.ifft2(freq_ishifted, dim=(-2, -1))
                frame_filtered = frame_filtered.real.to(orig_dtype)  # 转原精度+取实部

                # 6. 残差连接（原有逻辑完全不变，精度已对齐）
                frame_filtered = frame + 0.3 * frame_filtered
                filtered_batch.append(frame_filtered.squeeze(0))  # (C,H,W)

            # 拼接当前批次的所有关键帧（S=1，结果还是(1,C,H,W)）
            output.append(torch.stack(filtered_batch, dim=0))  # (S,C,H,W) → (1,C,H,W)

        # 关键修改2：去掉S=1的维度，恢复4维输出（适配后续模块）
        return torch.stack(output, dim=0).squeeze(1)  # (B,S,C,H,W) → (B,C,H,W)

class ReshapeSequence(nn.Module):
    """支持单帧复制的时序重塑模块：单帧→复制4帧→重塑为5维"""
    def __init__(self, num_frames=4):
        super().__init__()
        self.num_frames = num_frames  # 固定时序帧数=4

    def forward(self, x):
        """
        4维输入→5维时序张量：[B, C, H, W] → [B, num_frames, C, H, W]
        核心：每个样本扩展为num_frames帧，确保输出维度正确
        兼容场景：
        - 输入是单样本单帧：[1,3,640,640] → [1,4,3,640,640]（复制4帧）
        - 输入是多样本单帧：[2,3,640,640] → [2,4,3,640,640]（每个样本复制4帧）
        - 输入是多样本多帧：[2,3,640,640]（已按num_frames对齐）→ 直接reshape
        """
        # 1. 校验输入维度
        if x.dim() != 4:
            raise ValueError(f"输入必须是4维张量 [B, C, H, W]，当前是{x.dim()}维")

        num_frames = self.num_frames
        B, C, H, W = x.shape  # 原始batch_size=B，每个样本是1帧
        print(f"原始输入：x shape={x.shape}, 单个样本数={B}, 目标帧数={num_frames}")

        # 2. 关键修复1：每个样本复制为num_frames帧（而非整个batch复制）
        # 逻辑：[B, C, H, W] → [B, num_frames, C, H, W] → 展平为4维用于后续处理
        x = x.unsqueeze(1).repeat(1, num_frames, 1, 1, 1)  # 插入帧数维度，再复制
        # 展平为4维：[B×num_frames, C, H, W]（兼容原代码的后续处理逻辑）
        x = x.view(B * num_frames, C, H, W)
        B_total = x.shape[0]  # 正确更新总帧数：B×num_frames（如2×4=8）
        print(f"样本扩帧后：x shape={x.shape}（总帧数={B_total}）")

        # 3. 关键修复2：确保总帧数是num_frames的整数倍（冗余帧处理）
        B_total_aligned = (B_total // num_frames) * num_frames
        if B_total_aligned != B_total:
            x = x[:B_total_aligned]
            B_total = B_total_aligned
            print(f"截断冗余帧后：x shape={x.shape}")

        # 4. 计算真实batch_size，重塑为5维张量
        B_real = B_total // num_frames  # 正确：8//4=2
        assert B_real > 0, f"有效batch_size={B_real}无效！请检查输入数据"

        x_5d = x.view(B_real, num_frames, C, H, W)
        print(f"最终5维形状：{x_5d.shape}（元素数：{x_5d.numel()}）")

        return x_5d
class TimeDimensionCompress(nn.Module):
    """把5维时序特征(B,T,C,H,W)→4维单帧特征(B,C,H,W)，原有模块能直接用"""
    def __init__(self, pool_type="avg"):  # 用平均池化，保留多帧全局信息
        super().__init__()
        self.pool_type = pool_type

    def forward(self, x):
        # 输入5维(B,T,C,H,W)，对时间维度T做池化，删除T维度
        if self.pool_type == "avg":
            return torch.mean(x, dim=1, keepdim=False)  # 平均池化→4维(B,C,H,W)
        else:
            return torch.max(x, dim=1, keepdim=False)[0]  # 最大池化（可选）

