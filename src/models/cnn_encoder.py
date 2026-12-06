from typing import Optional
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
    Exposes get_target_layer() for Grad-CAM / Grad-CAM++ visualization.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        in_channels: int = 3,
        embed_dim: int = 128,
        pretrained: bool = False,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.backbone_name = backbone.lower()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self._target_layer: Optional[nn.Module] = None

        if self.backbone_name == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            net = tv_models.resnet18(weights=weights)
            # Adapt stem for 64x64 CT patches so layer4 stays 8x8 (crisper Grad-CAM)
            net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
            backbone_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
            self._target_layer = self.backbone.layer4[-1]

        elif self.backbone_name == "vgg16":
            weights = tv_models.VGG16_BN_Weights.DEFAULT if pretrained else None
            net = tv_models.vgg16_bn(weights=weights)
            if in_channels != 3:
                net.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
            self.backbone = nn.Sequential(
                net.features,
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(1),
            )
            backbone_dim = 512
            # Last Conv2d inside VGG16_BN features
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

        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional block/layer for Grad-CAM hooks."""
        if self._target_layer is None:
            raise RuntimeError(f"No convolutional target layer found for backbone '{self.backbone_name}'.")
        return self._target_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle 2D (B, H, W) input gracefully if single-slice unsqueezed
        if x.ndim == 3:
            x = x.unsqueeze(1)
        raw_feat = self.backbone(x)
        return self.projection(raw_feat)