import torch
from torchvision.transforms import v2
import cv2


def preprocess_image(img, device, size = (308,308), mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225] ):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    preprocess = v2.Compose([
        v2.ToImage(),
        v2.Resize(size, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.ToDtype(torch.float32, scale = True),
        v2.Normalize(
            mean = mean,
            std = std
        )
    ])
    return preprocess(img).unsqueeze(0).to(device) #shape (1,3,308,308)