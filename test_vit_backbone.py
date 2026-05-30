# test_vit_backbone.py
import torch
from detectron2.config import get_cfg, CfgNode
from detectron2.layers import ShapeSpec
from detectron2.modeling import Backbone, build_backbone

# Ensure your custom backbone code is importable
try:
    # If vit_backbone.py is in the same directory:
    from detectron2.modeling.backbone import vit_backbone # This will register 'ViTSimpleFPN'
    # Or if you placed it inside detectron2 structure:
    # from detectron2.modeling.backbone import vit_backbone
except ImportError as e:
    print(f"Error: Could not import vit_backbone.py: {e}")
    exit()

def test_vit_fpn_backbone():
    print("Starting ViT SimpleFPN Backbone Test...")

    cfg = get_cfg()

    # ViT specific configs (used by ViTSimpleFPN)
    cfg.MODEL.VIT = CfgNode()
    cfg.MODEL.VIT.NAME = "vit_tiny_patch16_224" # Use a small ViT model
    cfg.MODEL.VIT.PRETRAINED = False # For quick test

    # Backbone Name
    cfg.MODEL.BACKBONE.NAME = "ViTSimpleFPN" # Our new backbone

    # FPN configs (used by ViTSimpleFPN for channels/norm)
    cfg.MODEL.FPN = CfgNode()
    cfg.MODEL.FPN.OUT_CHANNELS = 256
    cfg.MODEL.FPN.NORM = "" # or "GN"

    # These are NOT needed by ViTSimpleFPN directly, as it defines its own structure.
    # cfg.MODEL.FPN.IN_FEATURES = ["vit_out"] # No longer needed like this
    # cfg.MODEL.FPN.TOP_BLOCK = CfgNode() # No longer needed like this
    # cfg.MODEL.FPN.TOP_BLOCK.NAME = "LastLevelMaxPool" # No longer needed

    # For ViT often pre-trained with ImageNet stats (RGB, 0-1 range then normalized)
    cfg.MODEL.PIXEL_MEAN = [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0]
    cfg.MODEL.PIXEL_STD = [0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0]
    cfg.INPUT.FORMAT = "RGB"

    input_shape = ShapeSpec(channels=3)
    print(f"Building backbone: {cfg.MODEL.BACKBONE.NAME} with ViT: {cfg.MODEL.VIT.NAME}")

    try:
        backbone = build_backbone(cfg, input_shape=input_shape)
        print("Backbone built successfully.")
    except Exception as e:
        print(f"Error building backbone: {e}")
        raise

    B, C, H, W = 1, 3, 224, 224
    dummy_input = torch.rand(B, C, H, W)
    print(f"Created dummy input tensor of shape: {dummy_input.shape}")

    backbone.eval()
    print("Performing forward pass...")
    try:
        with torch.no_grad():
            features = backbone(dummy_input)
        print("Forward pass successful.")
    except Exception as e:
        print(f"Error during forward pass: {e}")
        raise

    print("\nOutput feature maps from ViTSimpleFPN:")
    for name, tensor in features.items():
        print(f"  {name}: {tensor.shape}")

    print("\nBackbone output shapes and strides (from backbone.output_shape()):")
    output_shapes_spec = backbone.output_shape()
    for name, shape_spec in output_shapes_spec.items():
        print(f"  {name}: channels={shape_spec.channels}, stride={shape_spec.stride}")

    print("\nTest finished.")

if __name__ == "__main__":
    test_vit_fpn_backbone()