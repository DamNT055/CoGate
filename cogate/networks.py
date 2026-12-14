"""Classifiers: a small CNN for MNIST and Fashion-MNIST, ResNet-18 for CIFAR-10."""
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import stateless


def make_cnn():
    """Two conv layers and two linear layers; NeuralNetwork.forward flattens after index 5."""
    return nn.Sequential(
        nn.Conv2d(1, 6, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(6, 25, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Linear(49 * 25, 50, True),
        nn.ReLU(),
        nn.Linear(50, 10, True),
    )


def cnn_forward(cnn, x):
    x = cnn[:6](x)
    return cnn[6:](x.view(x.size(0), -1))


def cnn_functional_forward(cnn, state, x):
    """The CNN under another parameter state, without loading it into the module.

    Loading a teacher's state into the student between its forward and backward pass would break
    autograd, so the neighbor and teacher predictions run through this functional copy.
    """
    conv1, pool1, conv2, pool2 = cnn[0], cnn[2], cnn[3], cnn[5]
    x = F.conv2d(x, state['0.weight'], state.get('0.bias'), stride=conv1.stride, padding=conv1.padding,
                 dilation=conv1.dilation, groups=conv1.groups)
    x = F.max_pool2d(F.relu(x), pool1.kernel_size, pool1.stride, pool1.padding, pool1.dilation, pool1.ceil_mode)
    x = F.conv2d(x, state['3.weight'], state.get('3.bias'), stride=conv2.stride, padding=conv2.padding,
                 dilation=conv2.dilation, groups=conv2.groups)
    x = F.max_pool2d(F.relu(x), pool2.kernel_size, pool2.stride, pool2.padding, pool2.dilation, pool2.ceil_mode)
    x = x.view(x.size(0), -1)
    x = F.relu(F.linear(x, state['6.weight'], state.get('6.bias')))
    return F.linear(x, state['8.weight'], state.get('8.bias'))


def resnet_functional_forward(resnet, state, x):
    return stateless.functional_call(resnet, state, (x,))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        # bn1 and bn2 are not applied in forward (as in the code of the paper's runs). They stay
        # because they are part of the parameter vector that SGM sketches.
        self.bn1 = nn.GroupNorm(32, planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(32, planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(32, self.expansion * planes),
            )

    def forward(self, x):
        out = self.conv2(F.relu(self.conv1(x)))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(32, 64)     # not applied either; see BasicBlock
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = F.avg_pool2d(out, 4)
        return self.linear(out.view(out.size(0), -1))


def ResNet18(num_classes):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)
