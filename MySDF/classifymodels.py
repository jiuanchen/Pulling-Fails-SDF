import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import math


def pos_encode(x, L, inc_input = True):
    out = [x] if inc_input else []
    for i in range(L):
        w = (2.0 ** i) * torch.pi * x
        out.extend([torch.sin(w), torch.cos(w)])
    return torch.cat(out, dim=-1)


class Sine(nn.Module):
    def __init__(self, w0: float = 1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)


class SirenLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        w0: float = 1.0,
        is_first: bool = False,
        c: float = 6.0,
        use_bias: bool = True,
        apply_activation: bool = True,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=use_bias)
        self.w0 = w0
        self.is_first = is_first
        self.c = c
        self.apply_activation = apply_activation
        self.reset_parameters()


    def reset_parameters(self):
        fan_in = self.linear.in_features
        bound = 1.0 / fan_in if self.is_first else math.sqrt(self.c / fan_in) / self.w0
        nn.init.uniform_(self.linear.weight, -bound, bound)
        if self.linear.bias is not None:
            nn.init.uniform_(self.linear.bias, -bound, bound)

    def forward(self, x):
        x = self.linear(x)
        return torch.sin(self.w0 * x) if self.apply_activation else x


class KeyEncoder(nn.Module):

    def __init__(self, L = 4, hidden = 64, out_dim = 64):
        super().__init__()
        self.enc_level = L
        in_dim = (1 + 2 * L) * 3
        self.net = nn.Sequential(
            SirenLayer(in_dim, hidden, w0=30.0, is_first=True),
            SirenLayer(hidden, hidden, w0=1.0),
            SirenLayer(hidden, hidden, w0=1.0),
            SirenLayer(hidden, out_dim, w0=1.0, apply_activation=False),
        )

    def forward(self, xyz):
        feat = self.net(pos_encode(xyz, self.enc_level))
        return torch.max(feat, dim=0).values
    


class KeyEncoderPointNet(nn.Module):
    def __init__(self, L = 4, hidden = 64, out_dim = 64):
        super().__init__()
        self.L_pe = L

        in_dim = (1 + 2 * self.L_pe) * 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, xyz):
        # x = pos_encode(xyz, self.L_pe)
        x = pos_encode(xyz, self.L_pe).contiguous().float()   # float32 + contiguous

        feat = self.mlp(x)
        return torch.max(feat, dim=0).values



class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x):
        idt = x
        out = self.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        out += idt
        return self.relu(out)


class PointClassifier(nn.Module):
    def __init__(self, key_dim, L = 8, hidden = 128, usekeyemb = True, num_blocks = 3):
        super().__init__()
        self.usekeyemb = usekeyemb

        in_dim1 = (1 + 2 * L) * 3
        in_dim2 = (1 + 2 * L) * 3 + key_dim if usekeyemb else (1 + 2 * L) * 3

        enc = [nn.Linear(in_dim1, hidden), nn.ReLU(inplace=True)]
        enc += [ResBlock(hidden) for _ in range(num_blocks)]
        self.encoder = nn.Sequential(*enc)

        head_in = hidden + in_dim2
        head = [nn.Linear(head_in, hidden), nn.ReLU(inplace=True)]
        head += [ResBlock(hidden) for _ in range(num_blocks)]
        head += [nn.Linear(hidden, 1)]
        self.head = nn.Sequential(*head)
        nn.init.constant_(self.head[-1].bias, 0.01)

    def forward(self, xyz_enc, global_f, return_intermediate = False):
        h = self.encoder(xyz_enc)
        if self.usekeyemb:
            g = global_f.unsqueeze(0).expand(xyz_enc.size(0), -1)
            h = torch.cat([h, xyz_enc, g], dim=-1)
        else:
            h = torch.cat([h, xyz_enc], dim=-1)

        x2 = self.head[0](h)
        if return_intermediate:
            return x2
        for layer in self.head[1:]:
            x2 = layer(x2)
        return x2.squeeze(-1)


def point_classify_evaluate(classifier, key_enc, centers, loader, device, thr, L_key):
    classifier.eval(); key_enc.eval()
    centers = centers.to(device)
    global_f = key_enc(centers, L_key)
    ys, ps = [], []
    for xyz_enc, y in loader:
        xyz_enc, y = xyz_enc.to(device), y.to(device)
        logits = classifier(xyz_enc, global_f)
        probs = torch.sigmoid(logits)
        ys.append(y.cpu())
        ps.append((probs > thr).cpu().float())
    ys = torch.cat(ys).numpy()
    ps = torch.cat(ps).numpy()
    acc = accuracy_score(ys, ps)
    p, r, f1, _ = precision_recall_fscore_support(ys, ps, average="binary", zero_division=0)
    return acc, p, r, f1

