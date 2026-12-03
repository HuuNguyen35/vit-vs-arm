import torch
from torchvision.transforms import v2
import cv2
import matplotlib.pyplot as plt
import torch.nn.functional as F

def load_model():
    return torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
    )
    
def extract_features():
    pass

def extract_intermediate_features():
    pass

def apply_feature_binning():
    pass


