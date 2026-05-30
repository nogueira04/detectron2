import torch
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.modeling.backbone import build_vit_fpn

def test_vit_with_fpn():
    cfg = get_cfg()
    cfg.merge_from_file("configs/COCO-Detection/vit_fpn_config.yaml")
    cfg.freeze()

    model = build_model(cfg)  # builds Faster R-CNN with FPN on top of ViT
    model.eval()

    dummy_image = torch.randn((3, 224, 224))
    inputs = [{"image": dummy_image, "height": 224, "width": 224}]

    with torch.no_grad():
        outputs = model(inputs)

    print("Model output:", outputs)

if __name__ == "__main__":
    test_vit_with_fpn()
