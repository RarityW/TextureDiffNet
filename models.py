# -*- coding: utf-8 -*-
"""models.py —— 五个对比 / 消融模型

包含：
1. BasicCNN(hang)          自建 4 层基础卷积网络（Baseline 1）
2. ResNet18Baseline        标准 torchvision ResNet-18（Baseline 2）
3. TextureDiffNet          本文核心模型：富/贫纹理双分支 + 共享主干 + 差异对比融合
4. OnlyRichNet             消融 1：只用富纹理分支
5. OnlyPoorNet             消融 2：只用贫纹理分支

核心思想
--------
AI 生成图像在生成（上采样 / 反卷积）过程中会留下与自然相机成像不同的高频纹理痕迹，
且这种痕迹在「纹理复杂区域」与「纹理平坦区域」的表现并不相同。因此本模型：

    256×256 原图
        │ 切成 8×8=64 个 32×32 Patch，逐块计算四方向一阶差分绝对值之和作为纹理复杂度
        ├── 分数最高的 16 块 -> 4×4 拼成 128×128 富纹理重构图
        └── 分数最低的 16 块 -> 4×4 拼成 128×128 贫纹理重构图
        │
        ├─ 固定 SRM 高通残差层（不参与训练）─┐
        └─ 固定 SRM 高通残差层（不参与训练）─┤  两条分支共享同一个轻量 ResNet-18 主干
                                            │
                         F_rich, F_poor ────┴──> [F_rich, F_poor, |F_rich - F_poor|] -> 全连接 -> logits
"""

from __future__ import annotations

import math
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

__all__ = [
    "BasicCNN",
    "ResNet18Baseline",
    "TextureDiffNet",
    "OnlyRichNet",
    "OnlyPoorNet",
    "HighPassResidual",
    "ResNetBackbone",
    "select_texture_patches",
    "split_patches",
    "patch_texture_score",
    "assemble_patches",
    "build_model",
    "count_params",
    "MODEL_NAMES",
]

MODEL_NAMES = ["BasicCNN", "ResNet18Baseline", "TextureDiffNet", "OnlyRichNet", "OnlyPoorNet"]


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    """统计参数量（默认只统计可训练参数，固定高通层不计入）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ============================================================ 固定高通残差层
# 三个经典高通核：水平一阶差分 / 垂直一阶差分 / 四邻域拉普拉斯（SRM 简化版本）
_SRM_KERNELS = {
    "srm3": [
        [[0, 0, 0], [-1, 1, 0], [0, 0, 0]],      # 水平一阶（检测左右像素突变）
        [[0, -1, 0], [0, 1, 0], [0, 0, 0]],      # 垂直一阶（检测上下像素突变）
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],   # 四邻域拉普拉斯（二阶各向同性）
    ],
    "laplacian": [
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        [[-1, 0, 0], [0, 4, 0], [0, 0, -1]],
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
    ],
}


class HighPassResidual(nn.Module):
    """固定权重的高通滤波层：只提取高频残差，参数冻结、不参与反向传播。

    输入 (B,3,H,W) -> 输出 (B,3,H,W)，每个输出通道对应一个高通核（对 RGB 求均值）。
    权重以 buffer 形式注册，随 ``.to(device)`` 迁移，但不会被优化器更新。
    """

    def __init__(self, in_ch: int = 3, mode: str = "srm3"):
        super().__init__()
        kernels = _SRM_KERNELS[mode]
        weight = torch.zeros(len(kernels), in_ch, 3, 3, dtype=torch.float32)
        for o, k in enumerate(kernels):
            k = torch.tensor(k, dtype=torch.float32)
            k = k / k.abs().sum().clamp_min(1e-8)      # 归一化，保证各核响应量级一致
            weight[o] = (k / in_ch).unsqueeze(0)       # 对 RGB 三通道取平均
        self.register_buffer("weight", weight, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return F.conv2d(x, self.weight, bias=None, padding=1)

    def extra_repr(self) -> str:
        return f"out_channels={self.weight.shape[0]}, frozen=True"


# ============================================================ 纹理分块筛选
def split_patches(x: torch.Tensor, patch_size: int = 32) -> torch.Tensor:
    """把 (B,C,H,W) 切成 (B, N, C, P, P)，N = (H/P)*(W/P)，按行优先展开。"""
    b, c, h, w = x.shape
    if h % patch_size or w % patch_size:
        raise ValueError(f"图像尺寸 {h}x{w} 不能被 patch_size={patch_size} 整除")
    gh, gw = h // patch_size, w // patch_size
    p = x.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)  # B,C,gh,gw,P,P
    p = p.permute(0, 2, 3, 1, 4, 5).contiguous().view(b, gh * gw, c, patch_size, patch_size)
    return p


def patch_texture_score(patches: torch.Tensor) -> torch.Tensor:
    """计算每个 Patch 的纹理复杂度分数。

    分数 = 水平 / 垂直 / 主对角 / 副对角 四个方向一阶像素差分绝对值之和的均值。
    输入 (B,N,C,P,P)，输出 (B,N)。
    """
    def mean_abs(t: torch.Tensor) -> torch.Tensor:
        return t.abs().mean(dim=(-3, -2, -1))  # 对通道与空间求平均

    score = mean_abs(patches[..., :, 1:] - patches[..., :, :-1])      # 水平差分
    score = score + mean_abs(patches[..., 1:, :] - patches[..., :-1, :])          # 垂直差分
    score = score + mean_abs(patches[..., 1:, 1:] - patches[..., :-1, :-1])       # 主对角
    score = score + mean_abs(patches[..., 1:, :-1] - patches[..., :-1, 1:])       # 副对角
    return score


def assemble_patches(patches: torch.Tensor, idx: torch.Tensor, patch_size: int) -> torch.Tensor:
    """按索引把 K 个 Patch 拼回 grid×grid 的大图，K 必须是完全平方数。"""
    b, k = idx.shape
    c = patches.shape[2]
    grid = int(round(math.sqrt(k)))
    if grid * grid != k:
        raise ValueError(f"选块数 {k} 必须是完全平方数才能拼成方阵")
    index = idx.view(b, k, 1, 1, 1).expand(-1, -1, c, patch_size, patch_size)
    sel = torch.gather(patches, 1, index)                      # (B,K,C,P,P)
    sel = sel.view(b, grid, grid, c, patch_size, patch_size)
    out = sel.permute(0, 3, 1, 4, 2, 5).contiguous()           # (B,C,grid,P,grid,P)
    return out.view(b, c, grid * patch_size, grid * patch_size)


def select_texture_patches(
    x: torch.Tensor, patch_size: int = 32, num_patches: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回（富纹理重构图, 贫纹理重构图），均为 (B,3,128,128)。

    - 富纹理：分数最高的 num_patches 块，按分数从高到低填入 4×4 网格；
    - 贫纹理：分数最低的 num_patches 块，按分数从低到高填入 4×4 网格。
    """
    patches = split_patches(x, patch_size)
    n = patches.shape[1]
    k = min(num_patches, n)
    scores = patch_texture_score(patches)
    rich_idx = torch.topk(scores, k, dim=1, largest=True, sorted=True).indices
    poor_idx = torch.topk(scores, k, dim=1, largest=False, sorted=True).indices
    rich = assemble_patches(patches, rich_idx, patch_size)
    poor = assemble_patches(patches, poor_idx, patch_size)
    return rich, poor


# ============================================================ 轻量 ResNet-18 主干
class BasicBlock(nn.Module):
    """标准 ResNet BasicBlock（3×3 卷积 ×2 + 恒等/投影捷径）。"""

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class ResNetBackbone(nn.Module):
    """轻量 ResNet-18 主干（去掉分类头），通过 width 缩放通道数控制参数量。

    输入 128×128 的高通残差图：
        stem(3×3, s1) -> layer1(s2) -> layer2(s2) -> layer3(s2) -> layer4(s2) -> 全局平均池化
        128 -> 64 -> 32 -> 16 -> 8
    """

    def __init__(self, in_ch: int = 3, width: int = 32, layers=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(width, width, layers[0], stride=2)
        self.layer2 = self._make_layer(width, width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 2, width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 4, width * 8, layers[3], stride=2)
        self.out_dim = width * 8
        self.pool = nn.AdaptiveAvgPool2d(1)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [BasicBlock(in_ch, out_ch, stride=stride)]
        blocks += [BasicBlock(out_ch, out_ch, stride=1) for _ in range(num_blocks - 1)]
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return torch.flatten(self.pool(x), 1)


# ============================================================ Baseline 1
class BasicCNN(nn.Module):
    """基线 1：自建 4 层基础卷积网络（Conv-BN-ReLU ×2 + MaxPool 逐层下采样）。"""

    def __init__(self, in_ch: int = 3, dropout: float = 0.3):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.classifier(self.pool(self.features(x))).squeeze(1)


# ============================================================ Baseline 2
class ResNet18Baseline(nn.Module):
    """基线 2：标准 torchvision ResNet-18，直接吃整张 256×256 RGB 图像。"""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.backbone(x).squeeze(1)


# ============================================================ 本文模型
class TextureDiffNet(nn.Module):
    """核心模型：富/贫纹理双分支 + 固定高通残差 + 权重共享主干 + 差异对比融合。"""

    def __init__(
        self,
        patch_size: int = 32,
        num_patches: int = 16,
        backbone_width: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.high_pass = HighPassResidual(3)                     # 固定、不参与训练
        self.backbone = ResNetBackbone(3, width=backbone_width)  # 两分支权重共享
        feat = self.backbone.out_dim
        self.classifier = nn.Sequential(
            nn.Linear(feat * 3, 256),   # [F_rich, F_poor, |F_rich - F_poor|] 拼接
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def extract(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向过程的中间张量，供可视化脚本调用（不改变模型行为）。"""
        rich, poor = select_texture_patches(x, self.patch_size, self.num_patches)
        rich_res = self.high_pass(rich)
        poor_res = self.high_pass(poor)
        # 两分支合并成一个 batch 送进共享主干，减少小 batch 的 kernel 启动开销
        feats = self.backbone(torch.cat([rich_res, poor_res], dim=0))
        f_rich, f_poor = feats.chunk(2, dim=0)
        return {
            "rich": rich,
            "poor": poor,
            "rich_res": rich_res,
            "poor_res": poor_res,
            "f_rich": f_rich,
            "f_poor": f_poor,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        out = self.extract(x)
        diff = (out["f_rich"] - out["f_poor"]).abs()
        z = torch.cat([out["f_rich"], out["f_poor"], diff], dim=1)
        return self.classifier(z).squeeze(1)


class _SingleBranchNet(nn.Module):
    """消融基类：只用富纹理（或贫纹理）单分支做分类。"""

    mode = "rich"

    def __init__(self, patch_size: int = 32, num_patches: int = 16, backbone_width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.high_pass = HighPassResidual(3)
        self.backbone = ResNetBackbone(3, width=backbone_width)
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.out_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        rich, poor = select_texture_patches(x, self.patch_size, self.num_patches)
        img = rich if self.mode == "rich" else poor
        feat = self.backbone(self.high_pass(img))
        return self.classifier(feat).squeeze(1)


class OnlyRichNet(_SingleBranchNet):
    """消融 1：富纹理重构图 + 高通残差 + 轻量 ResNet-18。"""

    mode = "rich"


class OnlyPoorNet(_SingleBranchNet):
    """消融 2：贫纹理重构图 + 高通残差 + 轻量 ResNet-18。"""

    mode = "poor"


# ============================================================ 工厂函数
_MODEL_FACTORY = {
    "BasicCNN": lambda **kw: BasicCNN(),
    "ResNet18Baseline": lambda **kw: ResNet18Baseline(pretrained=kw.get("pretrained", False)),
    "TextureDiffNet": lambda **kw: TextureDiffNet(
        patch_size=kw.get("patch_size", 32),
        num_patches=kw.get("num_patches", 16),
        backbone_width=kw.get("backbone_width", 32),
    ),
    "OnlyRichNet": lambda **kw: OnlyRichNet(
        patch_size=kw.get("patch_size", 32),
        num_patches=kw.get("num_patches", 16),
        backbone_width=kw.get("backbone_width", 32),
    ),
    "OnlyPoorNet": lambda **kw: OnlyPoorNet(
        patch_size=kw.get("patch_size", 32),
        num_patches=kw.get("num_patches", 16),
        backbone_width=kw.get("backbone_width", 32),
    ),
}


def build_model(name: str, **kwargs) -> nn.Module:
    """按名字构建模型，便于训练脚本与可视化脚本复用。"""
    if name not in _MODEL_FACTORY:
        raise ValueError(f"未知模型 {name}，可选：{list(_MODEL_FACTORY)}")
    return _MODEL_FACTORY[name](**kwargs)


if __name__ == "__main__":
    # 维度自检：python models.py
    x = torch.randn(2, 3, 256, 256)
    for name in MODEL_NAMES:
        model = build_model(name).eval()
        with torch.no_grad():
            y = model(x)
        n = count_params(model)
        print(f"{name:<18s} out={tuple(y.shape)}  trainable_params={n/1e6:.2f}M")
    rich, poor = select_texture_patches(x)
    print("rich/poor patch shape:", tuple(rich.shape), tuple(poor.shape))
