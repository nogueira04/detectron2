import cv2
import torch
from detectron2.data import transforms as T
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.modeling.backbone import build_vit_fpn

im = cv2.imread("00019435.jpg")
im_resized = cv2.resize(im, (224, 224))  # (width=224, height=224)
image_tensor = torch.from_numpy(im_resized.transpose(2, 0, 1))
inputs = [{"image": image_tensor, "height": 224, "width": 224}]
cfg = get_cfg()
cfg.merge_from_file("configs/COCO-Detection/vit_fpn_config.yaml")
cfg.freeze()

model = build_model(cfg)  # builds Faster R-CNN with FPN on top of ViT
model.eval()

with torch.no_grad():
    outputs = model(inputs)

print("Model output:", outputs)
