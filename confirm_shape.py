import torch
import timm

model = timm.create_model("deit_base_patch16_224", pretrained=True)
model.eval()

# Create a dummy input of the size you're expecting, e.g. 224x224
dummy_input = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    # forward_features returns the feature map (or token sequence, depending on the model)
    feat = model.forward_features(dummy_input)

print("feat shape:", feat.shape)
