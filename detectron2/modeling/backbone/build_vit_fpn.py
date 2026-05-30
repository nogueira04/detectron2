import copy
from detectron2.modeling import BACKBONE_REGISTRY, build_backbone
from detectron2.modeling.backbone.fpn import FPN, LastLevelMaxPool
from detectron2.modeling.backbone.vit_backbone import build_vit_bottom_up

@BACKBONE_REGISTRY.register()
def build_vit_with_detectron2_fpn(cfg, input_shape):
    # 1) Make a clone so we can temporarily change the backbone name:
    cfg_clone = cfg.clone()
    cfg_clone.defrost()
    cfg_clone.MODEL.BACKBONE.NAME = "build_vit_bottom_up"  # The function that outputs res2..res5

    # 2) Build the bottom-up ViT
    bottom_up = build_backbone(cfg_clone)  # returns features {res2, res3, res4, res5}

    # 3) Get config for FPN
    in_features = cfg.MODEL.FPN.IN_FEATURES  # e.g. ["res2", "res3", "res4", "res5"]
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS  # e.g. 256

    # 4) Build the FPN
    fpn = FPN(
        bottom_up=bottom_up,
        in_features=in_features,  # must match the keys from bottom_up
        out_channels=out_channels,
        norm="",
        top_block=LastLevelMaxPool(),
        fuse_type="sum",
    )
    return fpn
