# MBT: Mini-batch Two-way Backtracking

MBT finds the learning rate for you. It runs a backtracking line search on a few mini-batches and works with gradient descent (GD), momentum (MMT) and Nesterov accelerated gradient (NAG).

This is the code for our paper:

> T. T. Truong and H.-T. Nguyen, *Backtracking Gradient Descent Method and Some Applications in Large Scale Optimisation. Part 2: Algorithms and Experiments*, Applied Mathematics & Optimization 84, 2557–2586 (2021). [Journal](https://doi.org/10.1007/s00245-020-09718-8) (open access), [arXiv preprint](https://arxiv.org/abs/1808.05160)

## Setup

```bash
conda env create -f environment.yml
conda activate MBT-optimizer
python -m pytest
```

The tests take a few seconds on a CPU and need no data. CIFAR-10 and CIFAR-100 are downloaded to `./data` the first time you need them. If you already have them, pass `--data-dir`.

## Using it in your own code

To find a learning rate for your model:

```python
from lr_backtrack import LRFinder, change_lr

finder = LRFinder(model, torch.optim.SGD(model.parameters(), lr=1), criterion)
lr = finder.backtrack(train_loader, alpha=0.5)  # the model is left unchanged
change_lr(optimizer, lr)
```

Batches should be `(inputs, targets)`. For anything else, leave out `criterion` and pass `loss_fn=my_loss`, where `my_loss(model, batch)` returns the loss.

For a full training run, use `fit` in `train.py` with `mbt=True`. It takes any PyTorch model on a single device, and it saves checkpoints and can resume. It trains with scaled MBT (see below) by default; `scaled=False` gives the method from the paper. With `scaled=False` you can also set `safeguard=True`, which holds the learning rate steadier and undoes epochs where the loss jumps. It is not in the paper and did not help on the paper's own experiments, so it is off by default.

## Beyond the paper: scaled MBT

The deep learning experiments in the paper are all image classification with convolutional networks. Scaled MBT (`scaled_mbt.py`) improves the method so that it generalizes better to different problems, architectures and datasets. It is the default in `fit` and `model_main.py`.

It still picks the learning rate with Armijo's condition on 20 mini-batches every epoch. What changes is the step: gradients are scaled per layer, as in [Muon](https://kellerjordan.github.io/posts/muon/) and Adam, and the rate follows a short warm-up and a cosine decay, with some weight decay.

```python
from scaled_mbt import ScaledMBT

optimizer = ScaledMBT(model, total_steps=epochs * len(train_loader))
for epoch in range(epochs):
    optimizer.search(train_loader, loss_fn)  # loss_fn(model, batch) returns the loss
    for batch in train_loader:
        model.zero_grad()
        loss_fn(model, batch).backward()
        optimizer.step()
```

We compared it with AdamW or NAG, tuned for each task and given about the same training time. The settings were developed on the first four tasks and kept the same for the rest. Scores are test means over 3 to 6 seeds.

| Task | Model | Scaled MBT | Best other method |
|---|---|---|---|
| CIFAR-10 | small Vision Transformer | 82.5 | 79.7 (AdamW) |
| Object detection (F1) | Faster R-CNN, ResNet18 | 91.9 | 90.1 (AdamW) |
| Text recognition (whole words) | CRNN with CTC | 93.7 | 93.2 (AdamW) |
| CIFAR-10 | ResNet18, 30 epochs | 93.5 | 93.3 (NAG) |
| CIFAR-100 | small Vision Transformer | 55.9 | 52.0 (AdamW) |
| CIFAR-100 | ResNet18, 30 epochs | 74.0 | 72.6 (NAG) |
| CIFAR-10 | MLP-Mixer | 82.8 | 78.9 (AdamW) |
| Segmentation (mean IoU) | U-Net | 90.4 | 89.2 (NAG) |

## Reproducing the paper

Results go to `history/`, one folder per run, and are never overwritten. Add `--resume` to continue a run, or `--help` to see all options. `--nonscaled` selects the method from the paper.

**Table 1**, the learning rate found from different starting points:

```bash
python lr_main.py --bn-init uniform
```

![Learning rates found across starting rates and batch sizes](table/table1.png)

**Table 2**, MBT against standard optimizers with fixed learning rates:

```bash
python op_main.py --bn-init uniform
python model_main.py --nonscaled --bn-init uniform --lr-start 0.01 --models ResNet18
```

![Best accuracy of each optimizer and learning rate](table/table2.png)

**Table 3**, five models on CIFAR-10 and CIFAR-100:

```bash
for dataset in 10 100; do
    python model_main.py --nonscaled --bn-init uniform --lr-start 0.01 --resume --dataset $dataset \
        --optimizers MMT NAG --models ResNet18 PreActResNet18 MobileNetV2 SENet18 DenseNet121
done
```

![Accuracy of MBT-MMT and MBT-NAG on five models](table/table3.png)

We reran ResNet18 with MBT-NAG, one seed per dataset, and got 93.87% on CIFAR-10 (93.85% in the paper) and 70.57% on CIFAR-100 (70.78% in the paper).

Two things to know before comparing numbers:

- PyTorch 1.2 changed how BatchNorm weights are initialized, which changes the learning rates MBT finds. `--bn-init uniform` restores the old behavior used in the paper.
- As in the original code, the best epoch is picked on the test set, so the accuracies are optimistic. For new work, use `--val-size 5000` to pick it on held-out training images.

## Citation

```bibtex
@article{truong2021backtracking,
  title   = {Backtracking Gradient Descent Method and Some Applications in Large Scale Optimisation. Part 2: Algorithms and Experiments},
  author  = {Truong, Tuyen Trung and Nguyen, Hang-Tuan},
  journal = {Applied Mathematics \& Optimization},
  volume  = {84},
  pages   = {2557--2586},
  year    = {2021},
  doi     = {10.1007/s00245-020-09718-8}
}
```

## Acknowledgements

This code builds on [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar), [pytorch-classification](https://github.com/bearpaw/pytorch-classification), [pytorch-lr-finder](https://github.com/davidtvs/pytorch-lr-finder) and [Muon](https://github.com/KellerJordan/Muon). Their licenses are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
