import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from detectron2.modeling import Backbone, BACKBONE_REGISTRY
from detectron2.layers import ShapeSpec, get_norm

# Helper to build a single FPN level (conv + optional upsample)
class FPNOutputBlock(nn.Module):
    def __init__(self, in_channels, out_channels, upsample_scale=None, norm="", top_block=None):
        super().__init__()
        self.upsample_scale = upsample_scale
        if upsample_scale:
            # For upsampling, typically in_channels is the out_channels of the previous (higher) FPN level
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1)
        else:
            # For the first FPN level from backbone or for a top_block from a lower FPN level
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1) # 1x1 to change channels

        # Lateral conv for features from backbone (if this is the first FPN layer from backbone)
        # Or 3x3 conv for FPN outputs (common FPN practice, but ViTDet uses 1x1)
        # To keep it simple like ViTDet, we will use 1x1 for projection.
        # If we wanted a 3x3, it would be:
        # self.output_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

        self.norm = get_norm(norm, out_channels) if norm else nn.Identity()
        self.top_block = top_block # e.g., nn.MaxPool2d for creating P5 from P4

    def forward(self, feature_from_backbone, feature_from_higher_fpn_level=None):
        if self.upsample_scale and feature_from_higher_fpn_level is not None:
            # This block is for an upsampled FPN level (e.g., P3 from P4)
            x = F.interpolate(feature_from_higher_fpn_level, scale_factor=self.upsample_scale, mode="nearest")
            x = self.conv(x) # Use the conv defined for upsampling path
        elif self.top_block and feature_from_higher_fpn_level is not None:
            # This block is for a top_block (e.g., P5 from P4)
            x = self.top_block(feature_from_higher_fpn_level) # Apply maxpool (or other)
            x = self.conv(x) # Apply 1x1 conv
        else:
            # This is the first FPN level, directly from the ViT backbone feature
            x = self.conv(feature_from_backbone) # Apply 1x1 conv to ViT feature

        x = self.norm(x)
        # If we used an output_conv (3x3): x = self.output_conv(x)
        return x


@BACKBONE_REGISTRY.register()
class ViTSimpleFPN(Backbone):
    def __init__(self, cfg, input_shape: ShapeSpec):
        super().__init__()

        vit_model_name = cfg.MODEL.VIT.NAME
        pretrained = cfg.MODEL.VIT.PRETRAINED
        self.vit_out_feature_key = "vit_feature"

        # 1. Initialize ViT
        self.vit = timm.create_model(vit_model_name, pretrained=pretrained, dynamic_img_size=True)


        print(f"--- ViT Model ({vit_model_name}) Attributes ---")
        if hasattr(self.vit, 'img_size'):
            print(f"self.vit.img_size: {self.vit.img_size}")
        else:
            print("self.vit.img_size: Not found")

        if hasattr(self.vit, 'patch_embed') and hasattr(self.vit.patch_embed, 'img_size'):
            print(f"self.vit.patch_embed.img_size: {self.vit.patch_embed.img_size}")
        else:
            print("self.vit.patch_embed.img_size: Not found")

        if hasattr(self.vit, 'patch_grid'):
            print(f"self.vit.patch_grid: {self.vit.patch_grid}") # This is important for interpolation
        else:
            print("self.vit.patch_grid: Not found")

        if hasattr(self.vit, 'pos_embed'):
            print(f"self.vit.pos_embed.shape: {self.vit.pos_embed.shape}")
        else:
            print("self.vit.pos_embed: Not found")

        # Check for flags that might control interpolation behavior
        known_flags = ['dynamic_img_size', 'gpfc_interpolate', 'no_embed_class']
        for flag in known_flags:
            if hasattr(self.vit, flag):
                print(f"self.vit.{flag}: {getattr(self.vit, flag)}")
            else:
                print(f"self.vit.{flag}: Not found")
        print("------------------------------------")

        # --- ATTEMPT TO MAKE PATCH_EMBED MORE FLEXIBLE ---
        if hasattr(self.vit, 'patch_embed') and hasattr(self.vit.patch_embed, 'strict_img_size'):
            self.vit.patch_embed.strict_img_size = False
            print(f"INFO: Successfully set self.vit.patch_embed.strict_img_size = False for {vit_model_name}")
        elif hasattr(self.vit, 'patch_embed') and not hasattr(self.vit.patch_embed, 'strict_img_size'):
             print(f"INFO: {vit_model_name}'s PatchEmbed does not have 'strict_img_size'. Assuming it's flexible or interpolation is handled later.")
        else:
            print(f"WARNING: Could not find self.vit.patch_embed or strict_img_size attribute for {vit_model_name}.")
        # --- END OF ATTEMPT ---

        self.vit_embed_dim = self.vit.embed_dim
        # Ensure patch_size is correctly obtained even if patch_embed is complex
        if hasattr(self.vit.patch_embed, 'patch_size') and isinstance(self.vit.patch_embed.patch_size, (tuple, list)):
            self.vit_patch_size = self.vit.patch_embed.patch_size[0]
        elif hasattr(self.vit, 'patch_size'): # Some timm models might store it directly
             self.vit_patch_size = self.vit.patch_size
        else:
            # Fallback or raise error - for vit_base_patch16_224, it's usually on patch_embed
            # For 'vit_base_patch16_224', self.vit.patch_embed.patch_size is (16,16)
            try:
                self.vit_patch_size = self.vit.patch_embed.proj.kernel_size[0] # Infer from conv kernel
                print(f"INFO: Inferred patch_size {self.vit_patch_size} from patch_embed.proj.kernel_size for {vit_model_name}")
            except AttributeError:
                raise AttributeError(f"Could not determine patch_size for ViT model {vit_model_name}")


        # Remove ViT classification head
        if hasattr(self.vit, 'head'): self.vit.head = nn.Identity()
        if hasattr(self.vit, 'fc_norm'): self.vit.fc_norm = nn.Identity()
        if hasattr(self.vit, 'head_dist'): self.vit.head_dist = None

        # 2. Define FPN parameters
        fpn_out_channels = cfg.MODEL.FPN.OUT_CHANNELS # Standard FPN output channels (e.g., 256)
        fpn_norm = cfg.MODEL.FPN.NORM

        # Define which FPN levels to output (e.g., p2, p3, p4, p5)
        # ViTDet typically uses P2, P3, P4, P5 from a single ViT feature map (stride 16)
        # Stride 16 from ViT will be our P4.
        # P5 from P4 via MaxPool. P3 from P4 via Upsample. P2 from P3 via Upsample.
        self.fpn_output_levels = ["p2", "p3", "p4", "p5"] # Desired output keys
        self._out_feature_strides = {}
        self._out_feature_channels = {}

        # P4: Directly from ViT features (stride 16)
        # ViT output is (B, embed_dim, H/patch, W/patch)
        # This will be projected to fpn_out_channels
        self.fpn_p4 = FPNOutputBlock(self.vit_embed_dim, fpn_out_channels, norm=fpn_norm)
        self._out_feature_strides["p4"] = self.vit_patch_size # Stride 16
        self._out_feature_channels["p4"] = fpn_out_channels

        # P5: From P4 using a MaxPool (stride 32)
        p5_top_block = nn.MaxPool2d(kernel_size=1, stride=2, padding=0) # Halves resolution
        self.fpn_p5 = FPNOutputBlock(fpn_out_channels, fpn_out_channels, norm=fpn_norm, top_block=p5_top_block)
        self._out_feature_strides["p5"] = self.vit_patch_size * 2 # Stride 32
        self._out_feature_channels["p5"] = fpn_out_channels

        # P3: From P4 using Upsampling (stride 8)
        # Input to P3's conv is P4 (fpn_out_channels)
        self.fpn_p3 = FPNOutputBlock(fpn_out_channels, fpn_out_channels, upsample_scale=2.0, norm=fpn_norm)
        self._out_feature_strides["p3"] = self.vit_patch_size // 2 # Stride 8
        self._out_feature_channels["p3"] = fpn_out_channels

        # P2: From P3 using Upsampling (stride 4)
        # Input to P2's conv is P3 (fpn_out_channels)
        self.fpn_p2 = FPNOutputBlock(fpn_out_channels, fpn_out_channels, upsample_scale=2.0, norm=fpn_norm)
        self._out_feature_strides["p2"] = self.vit_patch_size // 4 # Stride 4
        self._out_feature_channels["p2"] = fpn_out_channels

        self._out_features = sorted(self.fpn_output_levels) # Ensure order e.g. p2, p3, p4, p5

    def forward(self, images_tensor):
        # 1. Get ViT features
        x_vit = self.vit.forward_features(images_tensor) # B, num_patches+1, C
        if self.vit.cls_token is not None:
            x_vit = x_vit[:, 1:, :]  # Remove CLS token

        B, N, C_embed = x_vit.shape
        H_in, W_in = images_tensor.shape[-2:]
        H_feat = H_in // self.vit_patch_size
        W_feat = W_in // self.vit_patch_size
        assert H_feat * W_feat == N, f"Feature map size mismatch: {H_feat}*{W_feat} != {N}"

        # Reshape to B, C_embed, H_feat, W_feat (e.g., B, 192, 14, 14 for vit_tiny on 224x224)
        vit_feature_map = x_vit.permute(0, 2, 1).reshape(B, C_embed, H_feat, W_feat)

        # 2. Build FPN features
        features = {}

        # P4 from ViT feature map
        # `feature_from_backbone` for fpn_p4 is vit_feature_map
        features["p4"] = self.fpn_p4(feature_from_backbone=vit_feature_map)

        # P5 from P4
        # `feature_from_higher_fpn_level` for fpn_p5 is features["p4"]
        if "p5" in self.fpn_output_levels:
            features["p5"] = self.fpn_p5(feature_from_backbone=None, feature_from_higher_fpn_level=features["p4"])

        # P3 from P4
        # `feature_from_higher_fpn_level` for fpn_p3 is features["p4"]
        if "p3" in self.fpn_output_levels:
            features["p3"] = self.fpn_p3(feature_from_backbone=None, feature_from_higher_fpn_level=features["p4"])

        # P2 from P3
        if "p2" in self.fpn_output_levels and "p3" in features:
            features["p2"] = self.fpn_p2(feature_from_backbone=None, feature_from_higher_fpn_level=features["p3"])

        return {key: features[key] for key in self._out_features if key in features}


    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name], stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }