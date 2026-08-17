import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import trimesh
import os
import time
import logging
import torch.distributed as dist
import math
import mcubes
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
import datetime
from .classifymodels import *




class Discriminator(nn.Module):
    def __init__(self, inputdim = 4, hidden_dim = 128):
        super(Discriminator, self).__init__()
        self.inputdim = inputdim
        self.mlp = nn.Sequential(
            nn.Linear(inputdim,hidden_dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(hidden_dim,hidden_dim//2),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.global_feature = nn.Sequential(
            nn.Linear(hidden_dim//2,hidden_dim),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Linear(hidden_dim,1),
            nn.Sigmoid()
        )

    def forward(self, x):
        if x.dim() == 3 and x.shape[1] == self.inputdim:
            x = x.transpose(1, 2)                         
        mlp_x = self.mlp(x) 
        max_d, _ = torch.max(mlp_x, dim=1)  

        # min_d, _ = torch.min(mlp_x, dim=1)
        # var_d = torch.var(mlp_x, dim=1)
        # mean_d = torch.mean(mlp_x, dim=1)

        output = self.global_feature(max_d)  
        return output

    def sdf(self, x):
        return self.forward(x)
    
class DiscriminatorOld(nn.Module):
    def __init__(self):
        super(DiscriminatorOld, self).__init__()
        self.fc1 = nn.Linear(1, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 1)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.leaky_relu(self.fc1(x))
        x = self.leaky_relu(self.fc2(x))
        x = self.leaky_relu(self.fc3(x))
        x = self.sigmoid(self.fc4(x))
        return x  

    def sdf(self, x):
        return self.forward(x) 


class SDFNetwork(nn.Module):
    def __init__(
        self,
        d_in = 3,
        d_out = 1,
        d_hidden = 256,
        n_layers = 8,
        skip_in = (4,),
        multires = 0,
        bias = 0.5,
        scale = 1.0,
        geometric_init = True,
        weight_norm = True,
        inside_outside = False,

        inject_at = None,
        injectdim = None
    ):
        super(SDFNetwork, self).__init__()
        
        self.injectdim = injectdim
        self.inject_at = inject_at
        
        dims = [d_in] + [d_hidden] * n_layers + [d_out]
        self.num_layers = len(dims)            # n_layers+2
        self.skip_in = skip_in
        self.scale = scale
        self.embed_fn_fine = None 

        for l in range(self.num_layers - 1):
            in_dim = dims[l]
            out_dim = dims[l + 1]
            if l == inject_at:
                in_dim += self.injectdim
            if (l + 1) in skip_in:
                out_dim -= dims[0]

            lin = nn.Linear(in_dim, out_dim)
            if geometric_init:
                if l == self.num_layers - 2:
                    if not inside_outside:
                        torch.nn.init.normal_(lin.weight, mean=np.sqrt(np.pi) / np.sqrt(dims[l]), std=0.0001)
                        torch.nn.init.constant_(lin.bias, -bias)
                    else:
                        torch.nn.init.normal_(lin.weight, mean=-np.sqrt(np.pi) / np.sqrt(dims[l]), std=0.0001)
                        torch.nn.init.constant_(lin.bias, bias)
                elif multires > 0 and l == 0:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.constant_(lin.weight[:, 3:], 0.0)
                    torch.nn.init.normal_(lin.weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(out_dim))
                elif multires > 0 and l in self.skip_in:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
                    torch.nn.init.constant_(lin.weight[:, -(dims[0] - 3):], 0.0)
                else:
                    torch.nn.init.constant_(lin.bias, 0.0)
                    torch.nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))

            if weight_norm:
                lin = nn.utils.weight_norm(lin)

            setattr(self, f"lin{l}", lin)

        self.activation = nn.ReLU()

    def forward(self, inputs, keyenc_emb = None):

        if self.embed_fn_fine is not None:
            inputs = self.embed_fn_fine(inputs)
 
        inputs = inputs * self.scale


        if(keyenc_emb is not None):
            z = keyenc_emb.expand(inputs.size(0), -1)

        x = inputs
        for l in range(self.num_layers - 1):
            lin = getattr(self, f"lin{l}")
            if l in self.skip_in:
                x = torch.cat([x, inputs], dim=-1) / np.sqrt(2)
            if l == self.inject_at:
                x = torch.cat([x, z], dim=-1) / np.sqrt(2)
                # print(1111)
            x = lin(x)
            if l < self.num_layers - 2:
                x = self.activation(x)

        return x / self.scale


    def sdf(self, x, keyenc_emb = None):
        return self.forward(x, keyenc_emb)

    def sdf_hidden_appearance(self, x, keyenc_emb = None):
        return self.forward(x, keyenc_emb)

    def gradient(self, x, keyenc_emb = None):
        x.requires_grad_(True)
        y = self.sdf(x, keyenc_emb)            
        d_output = torch.ones_like(y, requires_grad=False, device=y.device)
        grad = torch.autograd.grad(
            outputs=y,
            inputs=x,
            grad_outputs=d_output,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return grad.unsqueeze(1)


    def load_ckpt(self, path):
        if path is None:
            raise ValueError("No SDF checkpoint path was provided.")
        pt_path = os.path.join(path, "sdf", "sdf_ckpt.pth")
        if not os.path.exists(pt_path):
            raise FileNotFoundError(f"Checkpoint not found: {pt_path}")
        sdf_ckpt = torch.load(pt_path, map_location="cpu")
        self.load_state_dict(sdf_ckpt["sdf_network_fine"])


    def query_function(self):
        return lambda pts: self.sdf(pts)

        