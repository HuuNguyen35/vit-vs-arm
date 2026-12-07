import torch
from torchvision.transforms import v2
import cv2
import matplotlib.pyplot as plt
import torch.nn.functional as F

def load_model(device, model_name = "facebookresearch/dinov2" , model_config = "dinov2_vits14"):
    return torch.hub.load(model_name, model_config).to(device).eval()
    
def extract_features(model, img_tensor):
    with torch.no_grad():
        feats = model.get_intermediate_layers(  #dinoV2 needs (1,3,308,308)
            img_tensor,
            n=[11],                  
            reshape=False,
            return_class_token=False,
            norm=False,              # the default is True
        )
    return feats[0]                  # shape (1, 484, 384)

def apply_feature_binning(patches, grid_w = 22, beta = 1):
    #patches is (1,484,384)
    if beta == 0:
        return patches
    
    embed_dim = patches.shape[-1] # 384
    spatial_grid = patches.reshape(1,grid_w,grid_w,embed_dim)  # spatial grid is (1,22,22,384)
    spatial_grid = spatial_grid.permute(0,3,1,2) # (1,384,22,22)

    descriptors = []
    
    for k in range(beta):
        win_size = 3 ** k

        pool = F.avg_pool2d(
            spatial_grid,
            kernel_size = win_size,
            stride = 1,
            padding = win_size//2,
            count_include_pad=False
        ) # (1,384,22,22)

        padded = F.pad(
            pool,
            pad = (win_size,win_size,win_size,win_size),
            mode = "replicate"
        )
        unfolded = F.unfold(
            padded,
            kernel_size=3,
            dilation =win_size,
            stride = 1
        ) # (1, 3456, 484)

        unfolded = unfolded.reshape(1,embed_dim,9,grid_w ** 2) # (1, 384, 9, 484)

        if k > 0:
            first_half = unfolded[:, :, :4, :] #(1, 384, 4, 484)
            second_half = unfolded[:,:,5:,:] #(1, 384, 4, 484)
            unfolded = torch.cat([first_half, second_half], dim = 2) # (1, 384, 8, 484) center bin removed
            
        descriptors.append(unfolded)

    binning = torch.cat(descriptors, dim = 2)
    # beta = 1: (1, 384, 9, 484)
    # beta = 2: (1, 384, 17, 484)
    # beta = 3: (1, 384, 25, 484)

    binning = binning.permute(0,3,2,1)
    binning = binning.reshape(1,grid_w ** 2, binning.shape[2] * binning.shape[3])
        
    return binning