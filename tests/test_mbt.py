"""Fast CPU tests on synthetic data: python -m pytest"""

import json
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train
import utils
from lr_backtrack import LRFinder
from models import MODELS, build_model
from train import OPTIMIZERS, fit


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make_loader(n=120, batch_size=20, shuffle=True):
    y = torch.randint(0, 10, (n,))
    means = torch.randn(10, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    return DataLoader(TensorDataset(means[y] + torch.randn(n, 3, 32, 32), y), batch_size, shuffle=shuffle)


@pytest.mark.parametrize("num_classes", [10, 100])
@pytest.mark.parametrize("name", ["LeNet", "ResNet18", "PreActResNet18", "MobileNetV2", "SENet18", "DenseNet121"])
def test_paper_models_output_shape(name, num_classes):
    assert build_model(name, num_classes).eval()(torch.randn(2, 3, 32, 32)).shape == (2, num_classes)


def test_every_registered_model_builds():
    for name in MODELS:
        with torch.device("meta"):
            build_model(name, 10)


def test_bn_init():
    weights = {i: build_model("ResNet18", 10, i).bn1.weight for i in ("ones", "uniform")}
    assert (weights["ones"] == 1).all()
    assert weights["uniform"].min() >= 0 and weights["uniform"].std() > 0.1
    assert (build_model("PreResNet20", 10, "uniform").bn.weight == 1).all()  # sets its own init


class Quadratic(nn.Module):
    """loss(w) = curvature / 2 * |w|^2, for which Armijo holds exactly when lr <= 2 * (1 - alpha) / curvature."""

    def __init__(self, curvature):
        super().__init__()
        self.w = nn.Parameter(torch.ones(4, dtype=torch.float64))
        self.curvature = curvature

    def forward(self, _):
        return self.curvature / 2 * self.w.square().sum()


@pytest.mark.parametrize("alpha", [1e-4, 0.5])
@pytest.mark.parametrize("lr_start", [100, 1, 1e-3, 1e-6])
def test_search_finds_largest_armijo_step(lr_start, alpha):
    curvature = 8.0
    net = Quadratic(curvature)
    loader = DataLoader(TensorDataset(torch.zeros(1, 1), torch.zeros(1)), batch_size=1)
    finder = LRFinder(net, torch.optim.SGD(net.parameters(), lr=lr_start), lambda out, _: out)
    lr = finder.backtrack(loader, alpha=alpha, beta=0.5, num_iter=1)
    bound = 2 * (1 - alpha) / curvature
    assert bound / 2 < lr <= bound
    assert torch.equal(net.w, torch.ones(4, dtype=torch.float64))


def test_search_rescales_and_restores_model():
    net = build_model("LeNet", 10)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    lrs = {}
    for justified in (True, False):
        finder = LRFinder(net, torch.optim.SGD(net.parameters(), lr=1.0), nn.CrossEntropyLoss())
        lrs[justified] = finder.backtrack(make_loader(shuffle=False), 1e-4, 0.5, 1, lr_justified=justified)
        assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())
    torch.manual_seed(0)
    assert 0 < lrs[True] < lrs[False]


@pytest.mark.parametrize("op_name", OPTIMIZERS)
def test_fit_every_optimizer(op_name, tmp_path):
    loaders = make_loader(), make_loader(40), None
    history = fit(build_model("LeNet", 10), loaders, op_name, 1e-3, tmp_path, "cpu", epochs=1)
    assert len(history["lr"]) == 1 and math.isfinite(history["loss_train"][0])
    assert json.loads((tmp_path / "history.json").read_text()) == history


@pytest.mark.parametrize("op_name", ["SGD", "MMT", "NAG"])
def test_resume_equals_uninterrupted(op_name, tmp_path):
    loaders = make_loader(), make_loader(40, shuffle=False), None
    kwargs = {"mbt": True, "stall_epochs": 0, "num_iter": 3}

    def run(folder, epochs, resume=False):
        torch.manual_seed(0)
        return fit(
            build_model("LeNet", 10), loaders, op_name, 0.1, folder, "cpu", epochs=epochs, resume=resume, **kwargs
        )

    full = run(tmp_path / "full", 5)
    run(tmp_path / "parts", 2)
    assert run(tmp_path / "parts", 5, resume=True) == full


def test_diverged_run_stops_early(tmp_path):
    loaders = make_loader(), make_loader(40), None
    history = fit(build_model("LeNet", 10), loaders, "MMT", 1e6, tmp_path, "cpu", epochs=20)
    assert len(history["lr"]) < 20
    assert len(fit(build_model("LeNet", 10), loaders, "MMT", 1e6, tmp_path, "cpu", resume=True)["lr"]) == len(
        history["lr"]
    )


def test_infinite_loss_counts_as_stale(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "run_epoch", lambda *a: (math.inf, 10.0))
    history = fit(build_model("LeNet", 10), (None, None, None), "SGD", 0.1, tmp_path, "cpu", patience=3)
    assert len(history["lr"]) == 5


def test_results_are_never_mixed_or_overwritten(tmp_path):
    def run(resume, **config):
        loaders = make_loader(), make_loader(40), None
        return fit(
            build_model("LeNet", 10), loaders, "SGD", 0.1, tmp_path, "cpu", epochs=1, resume=resume, config=config
        )

    first = run(False, batch_size=20)
    with pytest.raises(FileExistsError):
        run(False, batch_size=20)
    with pytest.raises(ValueError, match="batch_size"):
        run(True, batch_size=50)
    assert run(True, batch_size=20) == first


def test_heldout_split(monkeypatch):
    class FakeCIFAR:
        def __init__(self, root, train, transform, download=False):
            self.n, self.transform = (100 if train else 30), transform

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return i, self.transform

    monkeypatch.setitem(utils.CIFAR, 10, FakeCIFAR)
    train, valid, test = utils.get_loaders(10, 10, num_workers=0, val_size=20)
    ids = [{ds[i][0] for i in range(len(ds))} for ds in (train.dataset, valid.dataset)]
    assert len(ids[0]) == 80 and len(ids[1]) == 20 and not ids[0] & ids[1]
    assert len(train.dataset[0][1].transforms) > len(valid.dataset[0][1].transforms)  # no augmentation on valid
    assert len(test.dataset) == 30
    _, valid, test = utils.get_loaders(10, 10, num_workers=0)
    assert len(valid.dataset) == 30 and test is None
