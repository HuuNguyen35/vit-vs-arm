import torch
from torchvision.transforms import v2


def preprocess_image(img, size = (308,308), mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225] ):
    preprocess = v2.Compose([
        v2.ToImage(),
        v2.Resize(size, antialias=True),
        v2.ToDtype(torch.float32, scale = True),
        v2.Normalize(
            mean = mean,
            std = std
        )
    ])
    return preprocess(img)