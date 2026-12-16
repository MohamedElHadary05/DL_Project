# transfer learning encoders (ResNet / ConvNeXt / EfficientNetV2 / RegNetY)
#
# Every encoder exposes the same interface as ScratchEncoder:
#   blocks        nn.Sequential of stages, each lowering the resolution
#   out_channels  channels of the last stage
#   stage_channels channels after each stage (used by the colorization U-Net)
# so Classifier, the trainer, Grad-CAM, the U-Net and the caption model work
# with any of them unchanged.
import torch.nn as nn
from torchvision import models as tvm


class PretrainedEncoder(nn.Module):
    def __init__(self, stages, stage_channels, freeze=False, freeze_stages=0):
        super().__init__()
        self.blocks = nn.Sequential(*stages)
        self.stage_channels = list(stage_channels)
        self.out_channels = self.stage_channels[-1]
        # freeze=True: feature extraction. freeze_stages=k: partial fine-tuning,
        # the first k stages (generic edges / textures) keep their ImageNet weights.
        self.frozen_stages = len(stages) if freeze else freeze_stages
        self.frozen = freeze
        for stage in list(self.blocks)[:self.frozen_stages]:
            for p in stage.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        # Frozen stages also keep their BatchNorm running stats fixed.
        super().train(mode)
        for stage in list(self.blocks)[:self.frozen_stages]:
            stage.train(False)
        return self

    def forward(self, x):
        return self.blocks(x)

    def forward_stages(self, x):
        """Feature map after every stage (shallow -> deep), for skip connections."""
        feats = []
        for stage in self.blocks:
            x = stage(x)
            feats.append(x)
        return feats


def _weights(enum, pretrained, tag=None):
    if not pretrained:
        return None
    return enum[tag] if tag else enum.DEFAULT


def _resnet(builder, weights_enum, channels):
    def make(pretrained, tag, drop_path):
        net = builder(weights=_weights(weights_enum, pretrained, tag))
        stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        return [stem, net.layer1, net.layer2, net.layer3, net.layer4], channels
    return make


def _convnext(builder, weights_enum, channels):
    def make(pretrained, tag, drop_path):
        # stochastic depth: randomly skips residual blocks while training,
        # a strong regulariser for ConvNeXt fine-tuning.
        net = builder(weights=_weights(weights_enum, pretrained, tag),
                      stochastic_depth_prob=drop_path)
        f = net.features  # [stem, s1, down, s2, down, s3, down, s4]
        stages = [nn.Sequential(f[0], f[1]), nn.Sequential(f[2], f[3]),
                  nn.Sequential(f[4], f[5]), nn.Sequential(f[6], f[7])]
        return stages, channels
    return make


def _efficientnet_v2(builder, weights_enum, channels):
    def make(pretrained, tag, drop_path):
        net = builder(weights=_weights(weights_enum, pretrained, tag),
                      stochastic_depth_prob=drop_path)
        f = net.features  # stride 2 at f[0], f[2], f[3], f[4], f[6]
        stages = [nn.Sequential(f[0], f[1]), f[2], f[3], nn.Sequential(f[4], f[5]),
                  nn.Sequential(f[6], f[7])]
        return stages, channels
    return make


def _regnet(builder, weights_enum, channels):
    def make(pretrained, tag, drop_path):
        net = builder(weights=_weights(weights_enum, pretrained, tag))
        t = net.trunk_output
        return [net.stem, t.block1, t.block2, t.block3, t.block4], channels
    return make


ENCODERS = {
    "resnet18": _resnet(tvm.resnet18, tvm.ResNet18_Weights, [64, 64, 128, 256, 512]),
    "resnet50": _resnet(tvm.resnet50, tvm.ResNet50_Weights, [64, 256, 512, 1024, 2048]),
    "convnext_tiny": _convnext(tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights,
                               [96, 192, 384, 768]),
    "convnext_small": _convnext(tvm.convnext_small, tvm.ConvNeXt_Small_Weights,
                                [96, 192, 384, 768]),
    "convnext_base": _convnext(tvm.convnext_base, tvm.ConvNeXt_Base_Weights,
                               [128, 256, 512, 1024]),
    "efficientnet_v2_s": _efficientnet_v2(tvm.efficientnet_v2_s, tvm.EfficientNet_V2_S_Weights,
                                          [24, 48, 64, 160, 1280]),
    # SWAG weights: pretrained on 3.6B Instagram images, then ImageNet. The
    # strongest transfer weights torchvision has for a CNN (tag IMAGENET1K_SWAG_E2E_V1).
    "regnet_y_16gf": _regnet(tvm.regnet_y_16gf, tvm.RegNet_Y_16GF_Weights,
                             [32, 224, 448, 1232, 3024]),
}


def build_pretrained_encoder(name, pretrained=True, weights=None, freeze=False,
                             freeze_stages=0, drop_path=0.0):
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder '{name}', choose from {sorted(ENCODERS)}")
    stages, channels = ENCODERS[name](pretrained, weights, drop_path)
    return PretrainedEncoder(stages, channels, freeze, freeze_stages)


def ResNet18Encoder(pretrained=True, freeze=False):
    """Milestone 1 name, kept so old code and checkpoints still load."""
    return build_pretrained_encoder("resnet18", pretrained, freeze=freeze)
