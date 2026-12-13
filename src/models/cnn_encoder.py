from typing import List, Optional
import torch
import torch.nn as nn
import torchvision.models as tv_models


class Simple3DCNN(nn.Module):
    """Lightweight 3D CNN fallback for volumetric (B, C, D, H, W) CT patches."""

    def __init__(self, in_channels: int = 1, out_channels: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(64, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.out_dim = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.pool(feat).flatten(1)


class CNNEncoder(nn.Module):
    """
    Regularized 2D / 2.5D / 3D CNN feature extractor for CT pulmonary nodule patches.
    Supports freezing early pretrained layers to prevent overfitting on small CT cohorts
    while keeping the final conv block trainable for Grad-CAM / Grad-CAM++.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        in_channels: int = 3,
        embed_dim: int = 128,
        pretrained: bool = False,
        dropout: float = 0.30,
        freeze_early_layers: bool = False,
    ):
        super().__init__()
        self.backbone_name = backbone.lower()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.pretrained = bool(pretrained)
        # Only freeze early layers when pretrained weights are actually loaded
        self.freeze_early_layers = bool(freeze_early_layers and pretrained)
        self._target_layer: Optional[nn.Module] = None
        self._frozen_modules: List[nn.Module] = []

        if self.backbone_name == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            net = tv_models.resnet18(weights=weights)

            if pretrained:
                # Preserve ImageNet filters while keeping 64x64 -> 8x8 spatial resolution at layer4
                if in_channels == 3:
                    net.conv1.stride = (1, 1)
                else:
                    old_w = net.conv1.weight.data.mean(dim=1, keepdim=True)
                    new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=1, padding=3, bias=False)
                    new_conv.weight.data = old_w.repeat(1, in_channels, 1, 1)
                    net.conv1 = new_conv
            else:
                net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)

            net.maxpool = nn.Identity()
            backbone_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
            self._target_layer = self.backbone.layer4[-1]

            if self.freeze_early_layers:
                self._freeze_modules([net.conv1, net.bn1, net.layer1, net.layer2, net.layer3])

        elif self.backbone_name == "vgg16":
            weights = tv_models.VGG16_BN_Weights.DEFAULT if pretrained else None
            net = tv_models.vgg16_bn(weights=weights)
            if in_channels != 3:
                old_conv = net.features[0]
                new_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
                if pretrained:
                    new_conv.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
                    new_conv.bias.data = old_conv.bias.data.clone()
                net.features[0] = new_conv

            if self.freeze_early_layers:
                # Freeze blocks 1-4 (indices 0..33), keep final conv block 5 trainable for Grad-CAM++
                self._freeze_modules(list(net.features[:34]))

            self.backbone = nn.Sequential(
                net.features,
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(1),
            )
            backbone_dim = 512
            self._target_layer = [m for m in net.features.modules() if isinstance(m, nn.Conv2d)][-1]

        elif self.backbone_name == "simple_3d":
            net = Simple3DCNN(in_channels=in_channels, out_channels=128)
            self.backbone = net
            backbone_dim = net.out_dim
            self._target_layer = net.features[-3]

        else:
            import timm

            net = timm.create_model(
                backbone,
                pretrained=pretrained,
                in_chans=in_channels,
                num_classes=0,
            )
            self.backbone = net
            backbone_dim = net.num_features
            conv_layers = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
            self._target_layer = conv_layers[-1] if conv_layers else None

            if self.freeze_early_layers:
                for p in net.parameters():
                    p.requires_grad = False
                if self._target_layer is not None:
                    for p in self._target_layer.parameters():
                        p.requires_grad = True

        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def _freeze_modules(self, modules: List[nn.Module]) -> None:
        self._frozen_modules = list(modules)
        for mod in self._frozen_modules:
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

    def train(self, mode: bool = True) -> "CNNEncoder":
        super().train(mode)
        # Keep frozen BatchNorm layers locked in eval mode during training
        if mode and self._frozen_modules:
            for mod in self._frozen_modules:
                mod.eval()
        return self

    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional block/layer for Grad-CAM hooks."""
        if self._target_layer is None:
            raise RuntimeError(f"No convolutional target layer found for backbone '{self.backbone_name}'.")
        return self._target_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        raw_feat = self.backbone(x)
        return self.projection(raw_feat)
