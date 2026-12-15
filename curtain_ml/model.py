"""Curtain's frame-embedding models (ResNet-18 and RepVGG backbones)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn
from torchvision.models import resnet18


class RepVGGBlock(nn.Module):
    """Multi-branch 3x3 + 1x1 + identity block during training that folds
    algebraically into a single plain 3x3 Conv2d + ReLU for deployment."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, deploy: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.deploy = deploy
        self.nonlinearity = nn.ReLU(inplace=True)

        if deploy:
            self.rbr_reparam = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True
            )
        else:
            self.rbr_identity = (
                nn.BatchNorm2d(in_channels)
                if out_channels == in_channels and stride == 1
                else None
            )
            self.rbr_dense = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.nonlinearity(self.rbr_reparam(x))
        out = self.rbr_dense(x) + self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return self.nonlinearity(out)

    @staticmethod
    def _fuse_bn(branch: nn.Sequential | nn.BatchNorm2d | None, in_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
        if branch is None:
            return torch.tensor(0.0), torch.tensor(0.0)
        if isinstance(branch, nn.Sequential):
            kernel = branch[0].weight.detach().float()
            bn = branch[1]
        else:
            bn = branch
            kernel = torch.zeros((in_channels, in_channels, 3, 3), dtype=torch.float32, device=bn.weight.device)
            idx = torch.arange(in_channels, device=bn.weight.device)
            kernel[idx, idx, 1, 1] = 1.0
        std = (bn.running_var.detach().float() + bn.eps).sqrt()
        scale = bn.weight.detach().float() / std
        weight = kernel * scale.reshape(-1, 1, 1, 1)
        bias = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
        return weight, bias

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        w3, b3 = self._fuse_bn(self.rbr_dense, self.in_channels)
        w1, b1 = self._fuse_bn(self.rbr_1x1, self.in_channels)
        wid, bid = self._fuse_bn(self.rbr_identity, self.in_channels)
        return w3 + functional.pad(w1, [1, 1, 1, 1]) + wid, b3 + b1 + bid

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        weight, bias = self.get_equivalent_kernel_bias()
        dtype = self.rbr_dense[0].weight.dtype
        device = self.rbr_dense[0].weight.device
        self.rbr_reparam = nn.Conv2d(
            self.in_channels, self.out_channels, kernel_size=3, stride=self.stride, padding=1, bias=True
        ).to(device=device, dtype=dtype)
        self.rbr_reparam.weight.data.copy_(weight.to(dtype=dtype))
        self.rbr_reparam.bias.data.copy_(bias.to(dtype=dtype))
        del self.rbr_dense, self.rbr_1x1, self.rbr_identity
        self.deploy = True


class RepVGGBackbone(nn.Module):
    """Stride-32 RepVGG trunk + global average pool + linear projection.

    Matches ResNet-18's exact spatial contract (768x768 -> 24x24, 192x192 -> 6x6)
    with 512 output channels so rcmindex's shared-trunk pooling works unchanged.
    """

    def __init__(
        self,
        num_blocks: tuple[int, int, int, int],
        widths: tuple[int, int, int, int, int],
        embedding_dim: int = 128,
        deploy: bool = False,
    ):
        super().__init__()
        self.stage0 = RepVGGBlock(3, widths[0], stride=2, deploy=deploy)
        self.stage1 = self._make_stage(widths[0], widths[1], num_blocks[0], deploy)
        self.stage2 = self._make_stage(widths[1], widths[2], num_blocks[1], deploy)
        self.stage3 = self._make_stage(widths[2], widths[3], num_blocks[2], deploy)
        self.stage4 = self._make_stage(widths[3], widths[4], num_blocks[3], deploy)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(widths[4], embedding_dim)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, blocks: int, deploy: bool) -> nn.Sequential:
        layers = [RepVGGBlock(in_ch, out_ch, stride=2, deploy=deploy)]
        for _ in range(blocks - 1):
            layers.append(RepVGGBlock(out_ch, out_ch, stride=1, deploy=deploy))
        return nn.Sequential(*layers)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage0(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.stage4(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))

    def switch_to_deploy(self) -> None:
        for module in self.modules():
            if isinstance(module, RepVGGBlock):
                module.switch_to_deploy()


# Stride-32 backbones supported by CurtainEncoder.
# RepVGG variants use 512 final channels (matching ResNet-18) instead of 1280
# since Curtain's projection head is 128-D, keeping rcmindex feature maps 2.5x smaller.
BACKBONES = ("resnet18", "repvgg_a0", "repvgg_a1")


def _build_backbone(name: str, embedding_dim: int) -> nn.Module:
    if name == "resnet18":
        backbone = resnet18(weights=None)
        backbone.fc = nn.Linear(backbone.fc.in_features, embedding_dim)
        return backbone
    if name == "repvgg_a0":
        return RepVGGBackbone((2, 4, 14, 1), (48, 48, 96, 192, 512), embedding_dim)
    if name == "repvgg_a1":
        return RepVGGBackbone((2, 4, 14, 1), (64, 64, 128, 256, 512), embedding_dim)
    raise ValueError(f"Unknown backbone {name!r}; expected one of {BACKBONES}")


class CurtainEncoder(nn.Module):
    """A stride-32 CNN (ResNet-18 or RepVGG) that produces normalized frame embeddings."""

    def __init__(
        self,
        embedding_dim: int = 128,
        image_size: int = 192,
        backbone: str = "resnet18",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.image_size = image_size
        self.backbone_name = backbone
        self.backbone = _build_backbone(backbone, embedding_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Map a batch of images to unit-length embedding vectors.
        return functional.normalize(self.backbone(images), dim=1)

    def trunk(self) -> nn.Sequential:
        """Spatial feature extractor ([B, 3, H, W] -> [B, C, H/32, W/32])."""
        bb = self.backbone
        if isinstance(bb, RepVGGBackbone):
            return nn.Sequential(bb.stage0, bb.stage1, bb.stage2, bb.stage3, bb.stage4)
        return nn.Sequential(
            bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2, bb.layer3, bb.layer4
        )

    def head(self) -> nn.Linear:
        return self.backbone.fc

    def fuse_for_inference(self) -> "CurtainEncoder":
        """Fold eval BatchNorm/multi-branch blocks into plain Conv2d layers and
        switch weights to channels-last layout (cuts DRAM passes and CPU page faults)."""
        self.eval()
        bb = self.backbone
        if isinstance(bb, RepVGGBackbone):
            bb.switch_to_deploy()
            return self.to(memory_format=torch.channels_last)
        if isinstance(bb.bn1, nn.BatchNorm2d):
            bb.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(bb.conv1, bb.bn1)
            bb.bn1 = nn.Identity()
        for layer in (bb.layer1, bb.layer2, bb.layer3, bb.layer4):
            for block in layer:
                if isinstance(block.bn1, nn.BatchNorm2d):
                    block.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv1, block.bn1)
                    block.bn1 = nn.Identity()
                if isinstance(block.bn2, nn.BatchNorm2d):
                    block.conv2 = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv2, block.bn2)
                    block.bn2 = nn.Identity()
                if (
                    block.downsample is not None
                    and len(block.downsample) >= 2
                    and isinstance(block.downsample[0], nn.Conv2d)
                    and isinstance(block.downsample[1], nn.BatchNorm2d)
                ):
                    block.downsample[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()
        return self.to(memory_format=torch.channels_last)

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path, device: str = "cpu"
    ) -> "CurtainEncoder":
        # Load model weights and architecture settings from a saved run.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        model = cls(
            embedding_dim=int(config["embedding_dim"]),
            image_size=int(config["image_size"]),
            backbone=str(config.get("backbone", "resnet18")),
        )
        model.load_state_dict(checkpoint["model"])
        return model.to(device).eval()
