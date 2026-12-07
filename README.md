# What a feedforward network cannot see

Code and results for the CUDO Compute article [Feedforward neural networks: everything you need to know](https://www.cudocompute.com/blog/feedforward-neural-networks-everything-you-need-to-know). The script trains a feedforward network (MLP) and a small convolutional network (CNN) on CIFAR-10, once on normal images and once with every image's pixels shuffled into the same fixed order, and compares their test accuracy.

## What the experiment tests

A dense layer gives every input its own weights, so it treats its inputs as an unordered list. Shuffling the pixels of every image into the same new order loses no information, only which pixels sit next to each other. The MLP should not care. A CNN slides small filters over neighboring pixels, so it should lose most of its advantage.

The script runs four configurations:

- **MLP, normal images:** flatten each image into 3,072 numbers, then dense layers of 512 and 256 neurons and 10 outputs.
- **MLP, pixels shuffled:** the same network on shuffled images.
- **CNN, normal images:** three convolution blocks (32, 64 and 128 filters), then dense layers of 256 neurons and 10 outputs.
- **CNN, pixels shuffled:** the same network on shuffled images.

Each run trains for 15 epochs on 45,000 images, keeps the weights from its best epoch on 5,000 held-out validation images, and is scored once on the 10,000 test images. Both runs of each network start from the same weights.

## Results

| Run | Parameters | Test accuracy |
|---|---|---|
| MLP, normal images | 1,707,274 | 52.1% |
| MLP, pixels shuffled | 1,707,274 | 52.6% |
| CNN, normal images | 620,362 | 75.9% |
| CNN, pixels shuffled | 620,362 | 51.6% |

Chance is 10%, since CIFAR-10 has 10 classes. The MLP scored the same on both versions of the images. The CNN scored 23.8 points higher than the MLP on normal images, with about a third as many parameters, and fell to the MLP's level when the pixels were shuffled.

These are single runs with seed 0, so differences of a point or so between runs are not meaningful.

### Can a bigger MLP catch up?

`mlp_variants_cifar10.py` trains five MLPs on normal images for 30 epochs each, with the same split, optimizer and seed:

| Run | Parameters | Test accuracy | Training accuracy, epoch 30 | Validation accuracy, epoch 30 |
|---|---|---|---|---|
| Baseline (512, 256) | 1,707,274 | 52.1% | 92.9% | 51.5% |
| Wider (2,048, 1,024) | 8,401,930 | 52.8% | 89.7% | 52.8% |
| Deeper (5 x 512) | 2,629,130 | 53.7% | 95.5% | 52.9% |
| Wider + dropout 0.3 | 8,401,930 | 51.2% | 71.3% | 51.5% |
| Wider + dropout + augmentation | 8,401,930 | 48.5% | 49.6% | 49.2% |

None came within 20 points of the CNN. Dropout and augmentation closed the gap between training and validation accuracy but did not raise validation accuracy, and the augmented network was still improving slowly at epoch 30. The baseline reproduced the first experiment's 52.1% exactly.

## Files

| File | Contents |
|---|---|
| `mlp_vs_cnn_cifar10.py` | The main experiment: data loading, the pixel shuffle, both models, training, validation and test. |
| `mlp_variants_cifar10.py` | The follow-up: five MLP variants on normal images. |
| `results/results.json` | Test and best validation accuracy, parameter count, best epoch and training time for each run, plus the settings and hardware. |
| `results/history.csv` | Training loss and validation accuracy after every epoch of every run. |
| `results/run_log.txt` | The printed output of the recorded run. |
| `results/results_mlp_variants.json`, `results/history_mlp_variants.csv` | The same records for the follow-up, with training accuracy per epoch. |
| `requirements.txt` | The two packages the script needs. |

## Running it

```bash
pip install -r requirements.txt
python mlp_vs_cnn_cifar10.py
python mlp_variants_cifar10.py   # reuses ./data
```

The first run downloads CIFAR-10, about 170 MB, into `./data`. The whole dataset is then held in GPU memory as tensors, about 0.7 GB, so there are no DataLoader workers to configure. The script also runs when pasted into a single notebook cell.

The recorded run used a single NVIDIA T4 GPU with PyTorch 2.14.1. Training took about 10 seconds for each MLP run and about 29 seconds for each CNN run. It also runs on a CPU, only more slowly.

Options:

- `--epochs`: epochs per run (default 15)
- `--batch-size`: batch size (default 128)
- `--lr`: Adam learning rate (default 0.001)
- `--seed`: seed for the weights, the validation split and the batch order (default 0)
- `--data`: where to download CIFAR-10 (default `./data`)
- `--dry-run`: random images and 2 epochs, no download, to check the code runs

## Limits

Each configuration was run once, with one seed, one learning rate and no data augmentation. Augmentation would likely raise the CNN's accuracy on normal images, and it is left out so that the four runs differ only in the network and in whether the pixels are shuffled.

The code in this repository is released under the [MIT License](LICENSE).
