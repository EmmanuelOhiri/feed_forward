"""What a feedforward network cannot see: an MLP and a small CNN on CIFAR-10,
trained on normal images and on images whose pixels are shuffled in one fixed order.

Four runs, each scored on the 10,000-image CIFAR-10 test set:
  1. MLP on normal images
  2. MLP on pixel-shuffled images
  3. CNN on normal images
  4. CNN on pixel-shuffled images

The shuffle moves every pixel to a new position, the same new position in every
image, train and test alike. No information is lost, only which pixels sit next
to each other. A dense layer treats its inputs as an unordered list, so the MLP
should not care; a convolution looks at neighboring pixels, so the CNN should.

45,000 training images are used for training and 5,000 are held out for
validation. Each run keeps the weights from its best validation epoch and is
scored once on the test set at the end.

Needs: torch, torchvision (torchvision downloads CIFAR-10, about 170 MB).
Run:   python mlp_vs_cnn_cifar10.py
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="./data")
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dry-run", action="store_true", help="random images, no download")
args, _ = parser.parse_known_args()  # also works when pasted into a notebook cell

device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()

# ---------------------------------------------------------------- data
# The whole dataset fits in GPU memory (about 0.7 GB as float32), so it is loaded
# once as tensors and batched by index, with no DataLoader workers to manage.
if args.dry_run:
    g = torch.Generator().manual_seed(args.seed)
    train_x = torch.rand(2000, 3, 32, 32, generator=g)
    train_y = torch.randint(0, 10, (2000,), generator=g)
    test_x = torch.rand(500, 3, 32, 32, generator=g)
    test_y = torch.randint(0, 10, (500,), generator=g)
    args.epochs = 2
else:
    train_set = datasets.CIFAR10(args.data, train=True, download=True)
    test_set = datasets.CIFAR10(args.data, train=False, download=True)
    to_tensor = lambda d: torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255
    train_x, train_y = to_tensor(train_set), torch.tensor(train_set.targets)
    test_x, test_y = to_tensor(test_set), torch.tensor(test_set.targets)

# Normalize each color channel with statistics from the training images only
mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
std = train_x.std(dim=(0, 2, 3), keepdim=True)
train_x, test_x = (train_x - mean) / std, (test_x - mean) / std

# Hold out the last 10% of the (shuffled) training set for validation
rng = torch.Generator().manual_seed(args.seed)
order = torch.randperm(len(train_x), generator=rng)
n_val = len(train_x) // 10
val_idx, fit_idx = order[:n_val], order[n_val:]
splits = {
    "train": (train_x[fit_idx].to(device), train_y[fit_idx].to(device)),
    "val": (train_x[val_idx].to(device), train_y[val_idx].to(device)),
    "test": (test_x.to(device), test_y.to(device)),
}
print(f"device: {device}  train: {len(fit_idx)}  validation: {n_val}  test: {len(test_x)}")

# One fixed permutation of the 32 x 32 = 1,024 pixel positions, shared by all images
perm = torch.randperm(32 * 32, generator=torch.Generator().manual_seed(1234)).to(device)

def shuffle_pixels(x):
    """Move every pixel to the same new position in every image; all 3 channels move together."""
    return x.flatten(2)[:, :, perm].view_as(x)

# ---------------------------------------------------------------- models
class MLP(nn.Module):
    """Feedforward network: flatten the image, then three dense layers."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),                          # 3 x 32 x 32 image -> 3,072 inputs
            nn.Linear(3 * 32 * 32, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 10),                    # one output per class
        )
    def forward(self, x):
        return self.layers(x)

class CNN(nn.Module):
    """Small convolutional network: three conv blocks, then two dense layers."""
    def __init__(self):
        super().__init__()
        block = lambda c_in, c_out: nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.layers = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128),   # 32x32 -> 16x16 -> 8x8 -> 4x4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )
    def forward(self, x):
        return self.layers(x)

def count_params(model):
    return sum(p.numel() for p in model.parameters())

# ---------------------------------------------------------------- training
@torch.no_grad()
def accuracy(model, split, shuffled):
    model.eval()
    x, y = splits[split]
    correct = 0
    for i in range(0, len(x), 1000):
        xb = shuffle_pixels(x[i:i + 1000]) if shuffled else x[i:i + 1000]
        correct += (model(xb).argmax(1) == y[i:i + 1000]).sum().item()
    return 100 * correct / len(x)

history, results = [], []

def run(name, make_model, shuffled):
    torch.manual_seed(args.seed)                   # same starting weights for both image orders
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    x, y = splits["train"]
    best_val, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = torch.randperm(len(x), device=device).split(args.batch_size)
        total_loss = 0.0
        for idx in batches:
            xb = shuffle_pixels(x[idx]) if shuffled else x[idx]
            loss = F.cross_entropy(model(xb), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        val = accuracy(model, "val", shuffled)
        history.append({"run": name, "epoch": epoch, "train_loss": round(total_loss / len(x), 4),
                        "val_acc": round(val, 2)})
        if val > best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  {name:<22} epoch {epoch:>2}  train loss {total_loss / len(x):.3f}  val {val:.1f}%",
              flush=True)
    model.load_state_dict(best_state)
    test = accuracy(model, "test", shuffled)
    results.append({"run": name, "params": count_params(model), "best_epoch": best_epoch,
                    "val_acc": round(best_val, 2), "test_acc": round(test, 2),
                    "seconds": round(time.time() - t0, 1)})
    print(f"{name}: test accuracy {test:.1f}% (best validation epoch {best_epoch}), "
          f"{time.time() - t0:.0f} s", flush=True)

run("MLP, normal", MLP, shuffled=False)
run("MLP, pixels shuffled", MLP, shuffled=True)
run("CNN, normal", CNN, shuffled=False)
run("CNN, pixels shuffled", CNN, shuffled=True)

# ---------------------------------------------------------------- report
print(f"\nCIFAR-10 test accuracy (10 classes, chance = 10%), {args.epochs} epochs, seed {args.seed}")
print(f"{'run':<24}{'parameters':>12}{'test accuracy':>16}")
for r in results:
    print(f"{r['run']:<24}{r['params']:>12,}{r['test_acc']:>15.1f}%")
gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"\n{gpu}, torch {torch.__version__}, {time.time() - start:.0f} s total")

with open("results.json", "w") as f:
    json.dump({"results": results, "epochs": args.epochs, "seed": args.seed, "lr": args.lr,
               "batch_size": args.batch_size, "device": gpu, "torch": torch.__version__,
               "dry_run": args.dry_run}, f, indent=2)
with open("history.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["run", "epoch", "train_loss", "val_acc"])
    writer.writeheader()
    writer.writerows(history)
print("saved results.json and history.csv")
