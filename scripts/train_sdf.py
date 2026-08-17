import os
import glob
import torch
from torch.utils import data
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torch.optim.lr_scheduler import MultiStepLR

from torch.utils.cpp_extension import load

import argparse
import random
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from MySDF import SDFRunner


def parse_list(string):
    return [float(x) for x in string.strip("[]").split()]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the SDF reconstruction model from prepared point clouds."
    )

    parser.add_argument('--inputpath', required=True, help='Dataset directory containing slice2pointclouds/full.ply')
    parser.add_argument('--outpath', default= None, help='Output path for results')
    parser.add_argument('--epoch', type = int, default= 2000, help='Number of training iterations')
    parser.add_argument('--val_freq', type=int, default=1000, help='Mesh export interval')
    parser.add_argument('--mesh_resolution', type=int, default=256, help='Marching-cubes grid resolution')

    parser.add_argument('--device', default=0, type=int, help='GPU device ID')

    parser.add_argument('--useedge', type = int, default = 0)

    parser.add_argument('--ellipse', type = int, default= 1)
    parser.add_argument('--injectlayer', type = int, default = None)
    parser.add_argument('--keyopt', type=int, default=1, help='')

    parser.add_argument('--sdfjudge', type = int, default = 1)
    parser.add_argument('--usesign', type = int, default = 1)

    parser.add_argument('--usenegative', type = int, default= 1)
    parser.add_argument('--coordinate_range', type = float, default= 0.9)
    
    parser.add_argument(
        '--rand_or_not',
        action='store_true',
        help='Do not fix random seeds.',
    )
    parser.add_argument('--seed_set', type=int, default=42, help='Random seed')
    
    return parser.parse_args()

def set_randomness(args):
    if not args.rand_or_not:
        random.seed(args.seed_set)
        np.random.seed(args.seed_set)
        torch.manual_seed(args.seed_set)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed_set)
        # Uncomment the following lines if deterministic behavior is required
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False

def initialize_device(device_id):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by the custom SDF extension; CPU training is not supported."
        )
    if not 0 <= device_id < torch.cuda.device_count():
        raise ValueError(
            f"Invalid GPU device {device_id}; found {torch.cuda.device_count()} CUDA device(s)."
        )

    torch.cuda.set_device(device_id)
    device = torch.device(f'cuda:{device_id}')
    print(f"Using GPU: {device_id} ({torch.cuda.get_device_name(device_id)})")
    return device


def main():
    args = parse_args()
    if args.epoch < 1:
        raise ValueError("--epoch must be at least 1")
    if args.val_freq < 1:
        raise ValueError("--val_freq must be at least 1")
    if args.mesh_resolution < 16:
        raise ValueError("--mesh_resolution must be at least 16")
    set_randomness(args)
    
    if args.outpath is None:
        dir_name = 'sdf'

        if args.ellipse:
            dir_name += '_e'
        if args.usesign:
            dir_name += '_s'

        if args.injectlayer is not None:
            dir_name += '_i'
        if args.injectlayer and args.keyopt:
            dir_name += 'o'
        if args.sdfjudge:
            dir_name += '_j'
        if args.useedge == 0 and args.usenegative:
            dir_name += '_n'
        if args.useedge:
            dir_name += '_edge'
        else:
            dir_name += '_full'

        outpath = os.path.join(args.inputpath, 'out', dir_name)
    else:
        outpath = args.outpath

    os.makedirs(outpath, exist_ok=True)
    print(f"Output directory: {outpath}")

    device = initialize_device(args.device)
    # cu编译
    build_dir = PROJECT_ROOT / "build"
    cuda_source = PROJECT_ROOT / "MyCudaK" / "sdfcreate.cu"
    os.makedirs(build_dir, exist_ok=True)
    mysdfcreate_ext = load(
        name="mysdfcreate_ext",
        sources=[str(cuda_source)],
        build_directory=str(build_dir),
        verbose=True,
        )
    
    print("CUDA extension is ready. Initializing the SDF runner...")
    sdfrunner = SDFRunner(args, outpath, device, mysdfcreate_ext)

    print("SDF runner is ready. Starting training...")
    sdfrunner.train()


    # sdfrunner.save_checkpoint(file)
    # sdfrunner.load_checkpoint()

if __name__ == '__main__':
    main()
