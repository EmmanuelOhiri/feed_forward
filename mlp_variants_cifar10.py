"""Can a bigger feedforward network catch up with a CNN on CIFAR-10?

Trains five feedforward networks (MLPs) on normal CIFAR-10 images, with the same
data split, optimizer and evaluation as mlp_vs_cnn_cifar10.py, and reports test
accuracy for each:
  1. Baseline:              dense layers of 512 and 256 neurons (the original MLP)
  2. Wider:                 dense layers of 2,048 and 1,024 neurons
  3. Deeper:                five dense layers of 512 neurons
  4. Wider + dropout:       the wider network with dropout of 0.3 after each hidden layer
  5. Wider + dropout + aug: the same, trained on randomly flipped and shifted images

Each run trains for 30 epochs on 45,000 images, keeps the weights from its best
epoch on 5,000 held-out validation images, and is scored once on the 10,000
test images. The small CNN from mlp_vs_cnn_cifar10.py scored 75.9% for comparison.

Needs: torch, torchvision (reuses ./data if CIFAR-10 is already downloaded).
Run:   python mlp_variants_cifar10.py
"""
import argparse
import csv
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="./data")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dry-run", action="store_true", help="random images, no download")
args, _ = parser.parse_known_args()  # also works when pasted into a notebook cell

device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()

# ---------------------------------------------------------------- data (same as mlp_vs_cnn_cifar10.py)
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

mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
std = train_x.std(dim=(0, 2, 3), keepdim=True)
train_x, test_x = (train_x - mean) / std, (test_x - mean) / std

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

def augment(x):
    """Random horizontal flip and a random shift of up to 4 pixels, per image, on the GPU."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    padded = F.pad(x, (4, 4, 4, 4))
    dx, dy = torch.randint(0, 9, (2, len(x)), device=x.device)
    rows = (torch.arange(32, device=x.device)[None, :] + dy[:, None])        # (N, 32)
    cols = (torch.arange(32, device=x.device)[None, :] + dx[:, None])        # (N, 32)
    n = torch.arange(len(x), device=x.device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[n, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)

# ---------------------------------------------------------------- models
def mlp(hidden, dropout=0.0):
    """Flatten the image, then one dense layer per entry in `hidden`, then 10 outputs."""
    layers, width = [nn.Flatten()], 3 * 32 * 32
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        width = h
    layers.append(nn.Linear(width, 10))
    return nn.Sequential(*layers)

CONFIGS = [
    ("Baseline (512, 256)", lambda: mlp([512, 256]), False),
    ("Wider (2048, 1024)", lambda: mlp([2048, 1024]), False),
    ("Deeper (5 x 512)", lambda: mlp([512] * 5), False),
    ("Wider + dropout", lambda: mlp([2048, 1024], dropout=0.3), False),
    ("Wider + dropout + augmentation", lambda: mlp([2048, 1024], dropout=0.3), True),
]

# ---------------------------------------------------------------- training and evaluation
@torch.no_grad()
def accuracy(model, split):
    model.eval()
    x, y = splits[split]
    correct = sum((model(x[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item()
                  for i in range(0, len(x), 1000))
    return 100 * correct / len(x)

history, results = [], []

def run(name, make_model, augmented):
    torch.manual_seed(args.seed)
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    x, y = splits["train"]
    best_val, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for idx in torch.randperm(len(x), device=device).split(args.batch_size):
            xb = augment(x[idx]) if augmented else x[idx]
            loss = F.cross_entropy(model(xb), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_acc = accuracy(model, "train")
        val = accuracy(model, "val")
        history.append({"run": name, "epoch": epoch, "train_loss": round(total_loss / len(x), 4),
                        "train_acc": round(train_acc, 2), "val_acc": round(val, 2)})
        if val > best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  {name:<32} epoch {epoch:>2}  loss {total_loss / len(x):.3f}  "
              f"train {train_acc:.1f}%  val {val:.1f}%", flush=True)
    model.load_state_dict(best_state)
    results.append({"run": name, "params": sum(p.numel() for p in model.parameters()),
                    "best_epoch": best_epoch, "val_acc": round(best_val, 2),
                    "test_acc": round(accuracy(model, "test"), 2),
                    "seconds": round(time.time() - t0, 1)})
    print(f"{name}: test accuracy {results[-1]['test_acc']:.1f}% "
          f"(best validation epoch {best_epoch}), {time.time() - t0:.0f} s", flush=True)

for name, make_model, augmented in CONFIGS:
    run(name, make_model, augmented)

# ---------------------------------------------------------------- report
print(f"\nCIFAR-10 test accuracy, {args.epochs} epochs, seed {args.seed} (small CNN for comparison: 75.9%)")
print(f"{'run':<34}{'parameters':>12}{'test accuracy':>16}")
for r in results:
    print(f"{r['run']:<34}{r['params']:>12,}{r['test_acc']:>15.1f}%")
gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"\n{gpu}, torch {torch.__version__}, {time.time() - start:.0f} s total")

with open("results_mlp_variants.json", "w") as f:
    json.dump({"results": results, "epochs": args.epochs, "seed": args.seed, "lr": args.lr,
               "batch_size": args.batch_size, "device": gpu, "torch": torch.__version__,
               "dry_run": args.dry_run}, f, indent=2)
with open("history_mlp_variants.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["run", "epoch", "train_loss", "train_acc", "val_acc"])
    writer.writeheader()
    writer.writerows(history)
print("saved results_mlp_variants.json and history_mlp_variants.csv")
