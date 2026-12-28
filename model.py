"""CIFAR-10 adaptation of Umar Jamil's VerySimpleNet (hkproj/quantization-notes)."""

from torch import nn
from torch.ao.nn.quantized import FloatFunctional
from torch.ao import quantization as aq


class VerySimpleNet(nn.Module):
    def __init__(self, hidden_size_1=100, hidden_size_2=100):
        super().__init__()
        self.linear1 = nn.Linear(3 * 32 * 32, hidden_size_1)
        self.linear2 = nn.Linear(hidden_size_1, hidden_size_2)
        self.linear3 = nn.Linear(hidden_size_2, 10)
        self.relu = nn.ReLU()

    def forward(self, img):
        x = img.flatten(1)
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        return self.linear3(x)


class QuantizedVerySimpleNet(VerySimpleNet):
    """QuantStub and DeQuantStub become real conversions after aq.convert."""

    def __init__(self, hidden_size_1=100, hidden_size_2=100):
        super().__init__(hidden_size_1, hidden_size_2)
        self.quant = aq.QuantStub()
        self.dequant = aq.DeQuantStub()

    def forward(self, img):
        x = self.quant(img.flatten(1))
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        return self.dequant(self.linear3(x))


def conv_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class MiniUNet(nn.Module):
    """Small U-shaped classifier with two skip connections and ten logits."""

    def __init__(self):
        super().__init__()
        self.quant = aq.QuantStub()
        self.enc1 = conv_block(3, 16)
        self.enc2 = conv_block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.bridge = nn.Sequential(conv_block(32, 64), conv_block(64, 64))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        # Each skip connection needs its own activation range in INT8.
        self.cat2 = FloatFunctional()
        self.dec2 = conv_block(64 + 32, 32)
        self.cat1 = FloatFunctional()
        self.dec1 = conv_block(32 + 16, 16)
        self.readout = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Linear(16 * 4 * 4, 10)
        self.dequant = aq.DeQuantStub()

    def forward(self, img):
        x = self.quant(img)
        a = self.pool(self.enc1(x))                         # 16 x 16
        b = self.pool(self.enc2(a))                         #  8 x 8
        x = self.bridge(self.pool(b))                       #  4 x 4
        x = self.dec2(self.cat2.cat([self.up(x), b], dim=1))
        x = self.dec1(self.cat1.cat([self.up(x), a], dim=1))
        x = self.readout(x).flatten(1)
        return self.dequant(self.classifier(x))

    def fuse(self, *, qat):
        fuse = aq.fuse_modules_qat if qat else aq.fuse_modules
        for block in (self.enc1, self.enc2, *self.bridge, self.dec2, self.dec1):
            fuse(block, ["0", "1", "2"], inplace=True)
