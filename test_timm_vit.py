import cv2
import torch
from detectron2.data import transforms as T
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.modeling.backbone.timm_vit_backbone import build_timm_vit_backbone

# Load image
im = cv2.imread("00019435.jpg")
im = cv2.resize(im, (224, 224))

# Preprocessing
transform_gen = T.ResizeShortestEdge(short_edge_length=(224, 224), max_size=1333)
transformed = transform_gen.get_transform(im)
image_tensor = torch.from_numpy(transformed.apply_image(im).transpose(2, 0, 1)).float()

# Normalize
pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
image_tensor = (image_tensor - pixel_mean) / pixel_std
inputs = [{"image": image_tensor, "height": im.shape[0], "width": im.shape[1]}]

# Build config and model
cfg = get_cfg()
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.0

cfg.merge_from_file("configs/COCO-Detection/timm_vit.yaml")
model = build_model(cfg)
model.eval()

# Debugging feature outputs
print("Model output shapes:", model.backbone.output_shape())

# Inference
with torch.no_grad():
    outputs = model(inputs)
print(outputs)
