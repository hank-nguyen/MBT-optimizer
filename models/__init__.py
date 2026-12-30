"""CIFAR model zoo. `MODELS` maps a name to a factory that accepts `num_classes`."""

from functools import partial

from torch import nn

from .densenet import DenseNet121, DenseNet161, DenseNet169, DenseNet201, densenet_cifar
from .dpn import DPN26, DPN92
from .googlenet import GoogLeNet
from .lenet import LeNet, lenet
from .mobilenet import MobileNet
from .mobilenetv2 import MobileNetV2
from .pnasnet import PNASNetA, PNASNetB
from .preact_resnet import PreActResNet18, PreActResNet34, PreActResNet50, PreActResNet101, PreActResNet152
from .preresnet import preresnet
from .resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from .resnext import ResNeXt29_2x64d, ResNeXt29_4x64d, ResNeXt29_8x64d, ResNeXt29_32x4d
from .senet import SENet18
from .shufflenet import ShuffleNetG2, ShuffleNetG3
from .shufflenetv2 import ShuffleNetV2
from .vgg import VGG

_FACTORIES = [
    DenseNet121, DenseNet161, DenseNet169, DenseNet201, densenet_cifar, DPN26, DPN92, GoogLeNet, LeNet, MobileNet,
    MobileNetV2, PNASNetA, PNASNetB, PreActResNet18, PreActResNet34, PreActResNet50, PreActResNet101,
    PreActResNet152, ResNet18, ResNet34, ResNet50, ResNet101, ResNet152, ResNeXt29_2x64d, ResNeXt29_4x64d,
    ResNeXt29_8x64d, ResNeXt29_32x4d, SENet18, ShuffleNetG2, ShuffleNetG3, ShuffleNetV2,
]  # fmt: skip
MODELS = {f.__name__: f for f in _FACTORIES}
MODELS |= {name: partial(VGG, name) for name in ("VGG11", "VGG13", "VGG16", "VGG19")}
MODELS |= {f"PreResNet{depth}": partial(preresnet, depth=depth) for depth in (20, 32, 44, 56, 110)}

__all__ = ["MODELS", "build_model", "lenet", "preresnet", "VGG", *(f.__name__ for f in _FACTORIES)]


def build_model(name, num_classes, bn_init="ones"):
    """Build a model from `MODELS`.

    bn_init="uniform" draws BatchNorm weights from U(0, 1), the PyTorch default before 1.2 and therefore
    what the paper used. PyTorch 1.2 and later use ones, which lowers the learning rate MBT finds.
    """
    if bn_init not in ("ones", "uniform"):
        raise ValueError(f"bn_init must be 'ones' or 'uniform', got {bn_init!r}")
    net = MODELS[name](num_classes=num_classes)
    if bn_init == "uniform" and not name.startswith("PreResNet"):  # PreResNet sets its own init
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.uniform_(m.weight)
    return net
