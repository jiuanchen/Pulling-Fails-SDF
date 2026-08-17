import argparse, math, random
from pathlib import Path
from typing import Tuple, List

import numpy as np
import open3d as o3d
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from MySDF import *
import os

def seed_everything(seed = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_ply(path):
    return np.asarray(o3d.io.read_point_cloud(str(path)).points, dtype=np.float32)

class PointDataset(Dataset):
    def __init__(self, pos, neg, enc_level = 8, inc_input = True):
        print(pos.shape, neg.shape)
        coords = np.vstack((pos, neg)).astype(np.float32)
        labels = np.hstack((np.ones(len(pos)), np.zeros(len(neg)))).astype(np.float32)

        with torch.no_grad():
            self.xyz_enc = pos_encode(torch.from_numpy(coords), enc_level, inc_input).float()
            self.labels  = torch.from_numpy(labels)

    def __len__(self):  return len(self.labels)
    def __getitem__(self, idx):  return self.xyz_enc[idx], self.labels[idx]


def get_keypoints(pos_pts, k, cache_path):
    if cache_path.exists():
        return np.load(cache_path)
    labels = KMeans(k, random_state=0).fit_predict(pos_pts)
    centers = np.array([pos_pts[labels == i].mean(0) for i in range(k)], dtype=np.float32)
    print(centers)
    np.save(cache_path, centers)
    return centers


@torch.no_grad()
def evaluate(classifier, key_enc, centers,loader, device, thr, L_key):
    classifier.eval()
    key_enc.eval()
    global_f = key_enc(centers)
    ys, ps = [], []
    for xyz_enc, label in loader:
        xyz_enc, label = xyz_enc.to(device), label.to(device)
        prob = torch.sigmoid(classifier(xyz_enc, global_f))
        ys.extend(label.cpu().tolist())
        ps.extend((prob > thr).cpu().int().tolist())
    acc = accuracy_score(ys, ps)
    p, r, f1, _ = precision_recall_fscore_support(ys, ps, average="binary", zero_division=0)
    return acc, p, r, f1


def train_one_epoch(classifier, key_enc, centers, loader, opt, scaler, criterion, device, amp, L_key):
    classifier.train()
    key_enc.train()
    epoch_loss = 0.0
    global_f = key_enc(centers)             
    for xyz_enc, label in loader:
            xyz_enc, label = xyz_enc.to(device), label.to(device)
            global_f = key_enc(centers) 

            with torch.amp.autocast(device_type='cuda', enabled=amp):
                logit = classifier(xyz_enc, global_f)
                loss  = criterion(logit, label)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(key_enc.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)

            epoch_loss += loss.item() * len(xyz_enc)

    return epoch_loss / len(loader.dataset)


def train_model(data_dir, args):

    postive_train = load_ply(data_dir / "slice2pointclouds" / "train_pos.ply")
    negative_train = load_ply(data_dir / "slice2pointclouds" / "train_neg.ply")
    postive_test = load_ply(data_dir / "slice2pointclouds" / "test_pos.ply")
    negative_test = load_ply(data_dir / "slice2pointclouds" / "test_neg.ply")

    # ---------- 关键点 ----------
    # kpath = data_dir / f"kcenters_k{args.k}.npy"
    # centers_np = get_keypoints(postive_train, args.k, kpath)
    centers_np = load_ply(data_dir / "slice2pointclouds" / "full_fa.ply")
    centers = torch.from_numpy(centers_np).to(args.device)

    # ---------- 数据集 ----------
    train_ds = PointDataset(postive_train, negative_train, enc_level=args.L_pt)
    test_ds = PointDataset(postive_test, negative_test, enc_level=args.L_pt)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.bs*2, shuffle=False, num_workers=4, pin_memory=True)

    key_enc     = KeyEncoderPointNet(L = args.L_key, hidden=args.keyhidden, out_dim=args.key_dim).to(args.device)
    classifier  = PointClassifier(key_dim=args.key_dim, L=args.L_pt, hidden=args.hidden, usekeyemb = args.usekeyemb).to(args.device)
    opt         = torch.optim.AdamW(list(key_enc.parameters()) + list(classifier.parameters()), lr=args.lr)
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler      = torch.cuda.amp.GradScaler(enabled=args.amp)
    criterion   = nn.BCEWithLogitsLoss()

    best_f1, bad_cnt = 0.0, 0
    ckpt_path = data_dir / "out" / "classify"/ "best_classify_cfps_model.pt"

    for ep in tqdm(range(1, args.epochs + 1)):
        loss = train_one_epoch(classifier, key_enc, centers, train_loader, opt, scaler,
                               criterion, args.device, args.amp, args.L_key)
        scheduler.step()
        acc, p, r, f1 = evaluate(classifier, key_enc, centers, test_loader,
                                 args.device, args.thr, args.L_key)
        tqdm.write(f"[E{ep:03d}] loss={loss:.4f} acc={acc:.4f} p={p:.4f} r={r:.4f} f1={f1:.4f}")

        if f1 > best_f1:
            best_f1, bad_cnt = f1, 0
            torch.save({
                "key_enc": key_enc.state_dict(),
                "classifier": classifier.state_dict(),
                "centers": centers_np,
                "keypoint_enclevel": args.L_key,
                "keypoint_outdim": args.key_dim,
                "classify_enclevel": args.L_pt,
                "classify_hidden": args.hidden,
                "keyhidden": args.keyhidden,
            }, ckpt_path)
        else:
            bad_cnt += 1
        if bad_cnt >= args.patience:
            tqdm.write("Early stopped."); break
    tqdm.write(f"Best F1={best_f1:.4f}  ▶  {ckpt_path}")



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default='./data/liver2', help="folder with ply files")
    p.add_argument("--usekeyemb", type=bool, default=True, help="folder with ply files")
    
    p.add_argument("--L_key", type=int, default=0)
    p.add_argument("--keyhidden", type=int, default=128)
    p.add_argument("--key_dim", type=int, default=64)
   

    p.add_argument("--L_pt", type=int, default=0)
    p.add_argument("--hidden", type=int, default=256)

    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return args


def main() -> None:
    args = parse_args()
    os.makedirs( os.path.join(args.data, 'out', 'classify'), exist_ok = True)
    seed_everything(args.seed)
    tqdm.write(f"Device: {args.device}")
    train_model(Path(args.data), args)


if __name__ == "__main__":
    main()

# [E039] loss=0.0431 acc=0.9479 p=0.9485 r=0.9471 f1=0.9478
# [E092] loss=0.1262 acc=0.9528 p=0.9368 r=0.9710 f1=0.9536

