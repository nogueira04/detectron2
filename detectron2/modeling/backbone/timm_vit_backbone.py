import torch
import torch.nn as nn
import timm

from detectron2.modeling import BACKBONE_REGISTRY, Backbone
from detectron2.layers import ShapeSpec

class TimmViTBackbone(Backbone):
    """
    A Detectron2 Backbone wrapper around a timm Vision Transformer model.
    We'll return a single 'res5'-like feature map with a fixed stride, e.g. 16.
    """

    def __init__(self, model_name="vit_base_patch16_224", pretrained=True):
        """
        Args:
            model_name (str): A timm model name, e.g. "vit_base_patch16_224".
                              Many ViT variants in timm support flexible input size.
            pretrained (bool): Whether to load pretrained ImageNet weights.
        """
        super().__init__()

        # Create the ViT model in timm
        self.model = timm.create_model(model_name, pretrained=pretrained, in_chans=3)
        # By default, timm's forward_features(x) returns feature maps or a global-pooled embedding,
        # depending on the model and settings. For many ViTs, it will produce a spatial map of shape [B, C, H', W'].

        # Get final feature dimension
        self.embed_dim = self.model.num_features  # typically 768 for vit_base_patch16_224

        # We pretend we only have one "stage" called "res5"
        self._out_features = ["res5"]
        self._out_feature_channels = {"res5": self.embed_dim}
        # Typically, a ViT with 16-pixel patches can be considered stride=16 overall
        self._out_feature_strides = {"res5": 16}

    def forward(self, x):
        # x is [B, 3, H, W]
        # timm's forward_features -> [B, N, C] = [B, 197, 768]
        feat = self.model.forward_features(x)

        B, N, C = feat.shape  # e.g. (1, 197, 768)
        # drop class token at index 0
        feat = feat[:, 1:, :]   # now shape (B, 196, 768)

        # transpose so channels = 768 is dim=1
        feat = feat.transpose(1, 2)  # shape (B, 768, 196)

        # reshape 196 -> 14 x 14
        # (assuming patch=16 -> 224/16=14)
        patch_h, patch_w = 14, 14
        feat = feat.reshape(B, C, patch_h, patch_w)  # shape (B, 768, 14, 14)

        # Return a dict for detectron2
        return {"res5": feat}


    def output_shape(self):
        # Detectron2 needs this so it knows each feature's Channels and Stride.
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name],
                stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }


@BACKBONE_REGISTRY.register()
def build_timm_vit_backbone(cfg, input_shape: ShapeSpec):
    """
    Custom build function for detectron2.
    It reads config options if needed (e.g. model name).
    """
    # example: read model name from config if you'd like
    model_name = "vit_base_patch16_224"
    pretrained = True  # or read from config

    backbone = TimmViTBackbone(model_name=model_name, pretrained=pretrained)
    return backbone
