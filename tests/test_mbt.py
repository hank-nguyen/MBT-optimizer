"""Fast CPU tests on synthetic data: python -m pytest"""

import json
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import model_main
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
    kwargs = {"mbt": True, "scaled": False, "stall_epochs": 0, "num_iter": 3}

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


QUADRATIC_LR = 0.125  # largest 2^-k step below the Armijo bound for curvature 8 and alpha 0.5


def search_quadratic(loader, loss_fn, net=None, **kwargs):
    net = net or Quadratic(8.0)
    finder = LRFinder(net, torch.optim.SGD(net.parameters(), lr=1.0), loss_fn=loss_fn)
    return finder.backtrack(loader, alpha=0.5, beta=0.5, num_iter=1, **kwargs)


def test_random_layers_do_not_disturb_the_search():
    assert search_quadratic([0], lambda net, batch: net(batch) + 100 * torch.rand(())) == QUADRATIC_LR


def test_lr_max_limits_the_search():
    net = Quadratic(1e-3)  # flat: Armijo alone would accept far larger steps
    finder = LRFinder(net, torch.optim.SGD(net.parameters(), lr=100), lambda out, _: out, lr_max=1)
    assert 0.5 <= finder.backtrack([(0, 0)], lr_justified=False) <= 1


def test_frozen_and_unused_parameters_are_ignored():
    net = Quadratic(8.0)
    net.frozen = nn.Parameter(torch.ones(3), requires_grad=False)
    net.unused = nn.Parameter(torch.ones(3))
    assert search_quadratic([0], lambda net, batch: net(batch), net) == QUADRATIC_LR


def test_any_reiterable_loader():
    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            return iter(range(8))

    def loss_fn(net, batch):
        return net(batch)

    data = TensorDataset(torch.zeros(8, 1))
    by_batch = torch.utils.data.BatchSampler(range(8), 2, drop_last=False)
    for loader in (DataLoader(data, 2), DataLoader(data, batch_sampler=by_batch), [0] * 4):
        assert search_quadratic(loader, loss_fn) == QUADRATIC_LR / 2  # sqrt(4 batches)
    assert search_quadratic(DataLoader(Stream(), 2), loss_fn, num_batches=4) == QUADRATIC_LR / 2
    with pytest.raises(ValueError, match="num_batches"):
        search_quadratic(DataLoader(Stream(), 2), loss_fn)
    with pytest.raises(ValueError, match="no batches"):
        search_quadratic([], loss_fn, lr_justified=False)


@pytest.mark.parametrize("kwargs", [{"momentum": 0.9}, {"weight_decay": 1e-4}])
def test_search_rejects_other_optimizers(kwargs):
    net = Quadratic(8.0)
    with pytest.raises(ValueError, match="plain"):
        LRFinder(net, torch.optim.SGD(net.parameters(), lr=1.0, **kwargs), lambda out, _: out)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(12, 16)
        self.encoder = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.1, batch_first=True)
        self.head = nn.Linear(16, 12)

    def forward(self, tokens):
        return self.head(self.encoder(self.embed(tokens)))


def token_loss(net, batch):  # a dict batch, scored per token
    logits, labels = net(batch["tokens"]), batch["labels"]
    return (
        nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten()),
        (logits.argmax(-1) == labels).sum(),
        labels.numel(),
    )


def regression_loss(net, batch):  # no score: the valid loss selects the best epoch
    return nn.functional.mse_loss(net(batch[0]), batch[1])


def make_problem(name):
    if name == "tokens":
        tokens = torch.randint(0, 12, (400, 8))
        data = [{"tokens": t, "labels": (t + 1) % 12} for t in tokens]
        return TinyTransformer(), data, token_loss
    x = torch.randn(400, 3, 8, 8)
    if name == "segmentation":
        return nn.Conv2d(3, 2, 3, padding=1), TensorDataset(x, (x[:, 0] > 0).long()), None
    net = nn.Sequential(nn.Flatten(), nn.Linear(192, 16), nn.Tanh(), nn.Linear(16, 1))
    return net, TensorDataset(x, x.flatten(1)[:, :3].sum(1, keepdim=True)), regression_loss


@pytest.mark.parametrize("op_name", ["SGD", "MMT", "NAG"])
@pytest.mark.parametrize("name", ["tokens", "segmentation", "regression"])
def test_fit_other_problems(name, op_name, tmp_path):
    net, data, loss_fn = make_problem(name)
    loaders = DataLoader(data, 20, shuffle=True), DataLoader(data, 20), DataLoader(data, 20)
    kwargs = {"loss_fn": loss_fn, "mbt": True, "scaled": False, "lr_max": 1, "epochs": 5}
    history = fit(net, loaders, op_name, 1.0, tmp_path, "cpu", **kwargs)
    assert history["loss_train"][-1] < 0.8 * history["loss_train"][0]
    if name == "regression":
        assert history["acc_valid"] == [None] * 5 and history["loss_test"] == min(history["loss_valid"])
    else:
        assert history["acc_test"] == max(history["acc_valid"])


def test_loss_only_run_that_never_gets_a_finite_loss(tmp_path):
    data = [(torch.ones(4, 1), torch.full((4, 1), math.nan))]
    history = fit(nn.Linear(1, 1), (data, data, data), "SGD", 0.1, tmp_path, "cpu", loss_fn=regression_loss)
    assert len(history["lr"]) == 1 and "loss_test" not in history


def test_score_only_in_eval_mode(tmp_path):  # as in detection, where a score needs decoded predictions
    net, data, _ = make_problem("segmentation")

    def loss_fn(net, batch):
        loss, *scored = train.classification()(net, batch)
        return loss if net.training else (loss, *scored)

    loaders = DataLoader(data, 20), DataLoader(data, 20), None
    history = fit(net, loaders, "NAG", 1.0, tmp_path, "cpu", loss_fn=loss_fn, mbt=True, epochs=2)
    assert history["acc_train"] == [None, None] and history["acc_valid"][-1] > 50


def test_safeguard_rescues_a_diverging_run(tmp_path):
    def run(safeguard):
        torch.manual_seed(0)
        net, data, loss_fn = make_problem("tokens")
        loaders = DataLoader(data, 20, shuffle=True), DataLoader(data, 20), None
        kwargs = {"loss_fn": loss_fn, "mbt": True, "scaled": False, "safeguard": safeguard, "epochs": 3}
        return fit(net, loaders, "NAG", 1.0, tmp_path / str(safeguard), "cpu", **kwargs)

    assert not math.isfinite(run(False)["loss_train"][-1])
    assert run(True)["acc_valid"][-1] > 0.99


def test_safeguard_holds_the_rate_between_its_limits(monkeypatch, tmp_path):
    searches = iter([(0.10, 1.0), (0.02, 0.5), (0.03, 0.05), (0.20, 1.0)])  # (rescaled, before rescaling)

    def backtrack(self, *args, **kwargs):
        self.start_loss = 1.0
        rate, self.lr_armijo = next(searches)
        return rate

    monkeypatch.setattr(train.LRFinder, "backtrack", backtrack)
    monkeypatch.setattr(train, "run_epoch", lambda *a: (1.0, 10.0))
    loaders = None, None, None
    kwargs = {"mbt": True, "scaled": False, "safeguard": True, "epochs": 4}
    history = fit(nn.Linear(1, 1), loaders, "NAG", 1.0, tmp_path, "cpu", **kwargs)
    assert history["lr"] == [0.10, 0.10, 0.05, 0.20]  # start, held, limited by Armijo, raised


def test_safeguard_resume_equals_uninterrupted(tmp_path):
    def run(folder, epochs, resume=False):
        torch.manual_seed(0)
        net, data, loss_fn = make_problem("tokens")
        loaders = DataLoader(data, 20, shuffle=True), DataLoader(data, 20), None
        kwargs = {"loss_fn": loss_fn, "mbt": True, "scaled": False, "safeguard": True, "epochs": epochs}
        return fit(net, loaders, "NAG", 1.0, tmp_path / folder, "cpu", resume=resume, **kwargs)

    full = run("full", 4)
    run("parts", 2)
    assert run("parts", 4, resume=True) == full


def fit_scaled(name, folder, **kwargs):
    torch.manual_seed(0)
    net, data, loss_fn = make_problem(name)
    loaders = DataLoader(data, 20, shuffle=True), DataLoader(data, 20), None
    return fit(net, loaders, "NAG", 1.0, folder, "cpu", **{"loss_fn": loss_fn, "mbt": True, "epochs": 6} | kwargs)


@pytest.mark.parametrize("name", ["tokens", "segmentation", "regression"])
def test_scaled_is_the_default_and_learns(name, tmp_path):
    history = fit_scaled(name, tmp_path, patience=-1)  # no early stopping
    assert len(history["lr"]) == 6 and history["lr"] == sorted(history["lr"], reverse=True)
    assert history["loss_train"][-1] < 0.5 * history["loss_train"][0]
    assert torch.load(tmp_path / "last.pt")["state"]["scaled"]


def test_scaled_resume_equals_uninterrupted(monkeypatch, tmp_path):
    full = fit_scaled("tokens", tmp_path / "full")
    searches, search = [], train.ScaledMBT.search

    def interrupted(self, *args):
        searches.append(1)
        if len(searches) == 4:
            raise KeyboardInterrupt
        return search(self, *args)

    monkeypatch.setattr(train.ScaledMBT, "search", interrupted)
    with pytest.raises(KeyboardInterrupt):
        fit_scaled("tokens", tmp_path / "parts")
    assert fit_scaled("tokens", tmp_path / "parts", resume=True) == full
    with pytest.raises(ValueError, match="planned for 120 steps"):
        fit_scaled("tokens", tmp_path / "parts", resume=True, epochs=8)
    with pytest.raises(ValueError, match="scaled=True"):
        fit_scaled("tokens", tmp_path / "parts", resume=True, scaled=False)


def test_safeguard_needs_the_published_method(tmp_path):
    with pytest.raises(ValueError, match="scaled=False"):
        fit_scaled("tokens", tmp_path, safeguard=True)


def test_command_line_defaults_to_scaled(monkeypatch, tmp_path):
    def run(*args):
        calls = []

        def fake_fit(net, loaders, op_name, lr, run_dir, device, **kwargs):
            calls.append((kwargs["scaled"], op_name, lr, run_dir.name, "scaled" in kwargs["config"]))
            return {"acc_valid": [1.0]}

        monkeypatch.setattr(model_main, "fit", fake_fit)
        monkeypatch.setattr(model_main, "get_loaders", lambda *a: None)
        monkeypatch.setattr("sys.argv", ["model_main.py", "--device", "cpu", "--out-dir", str(tmp_path), *args])
        model_main.main()
        return calls

    assert run() == [(True, "NAG", 100, "LeNet_cifar10_ScaledMBT_bn-ones_seed0", True)]
    names = [f"LeNet_cifar10_MBT-{op}_bn-ones_seed0" for op in ("SGD", "MMT", "NAG")]
    assert [(c[0], c[3], c[4]) for c in run("--nonscaled")] == [(False, name, False) for name in names]
    with pytest.raises(SystemExit):
        run("--optimizers", "NAG")
