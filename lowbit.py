"""Shared W4A4 and W6A6 reference inference with packed weights and FP32 math."""

import torch
from torch import nn
from torch.ao import quantization as aq

from model import MiniUNet
from train import architecture_of, initialize, prepare_qat


def prepare(net, *, qat, bits, fake_quant=aq.FakeQuantize):
    """PTQ observes float outputs during calibration. QAT simulates rounding from step one."""
    if bits not in (4, 6):
        raise ValueError("Expected 4 or 6 bits")
    levels = 1 << bits
    observer = aq.MovingAverageMinMaxObserver if qat else aq.MinMaxObserver
    config = aq.QConfig(
        activation=fake_quant.with_args(observer=observer, dtype=torch.quint8,
                                       quant_min=0, quant_max=levels - 1, reduce_range=False),
        weight=fake_quant.with_args(observer=observer, dtype=torch.qint8,
                                   qscheme=torch.per_tensor_symmetric,
                                   quant_min=-levels // 2, quant_max=levels // 2 - 1,
                                   reduce_range=False),
    )
    model = prepare_qat(net, qconfig=config)
    if isinstance(model, MiniUNet):
        # Average pooling creates new values between grid points before the classifier.
        model.readout.activation_post_process = config.activation()
        model.readout.register_forward_hook(lambda m, x, y: m.activation_post_process(y))
    if not qat:
        model.eval().apply(aq.disable_fake_quant)
    return model


def pack6(weight, scale):
    """Pack four signed 6-bit codes into three bytes, least significant bits first."""
    values = torch.fake_quantize_per_tensor_affine(weight.flatten(), scale, 0, -32, 31)
    codes = (torch.round(values / scale) + 32).to(torch.uint8)
    a, b, c, d = nn.functional.pad(codes, (0, -codes.numel() % 4)).view(-1, 4).unbind(1)
    data = torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), dim=1)
    return data.flatten()[:(6 * codes.numel() + 7) // 8].clone()


def unpack6(data, scale, count):
    """Reconstruct the signed grid, discarding padding in the last byte."""
    a, b, c = nn.functional.pad(data, (0, -data.numel() % 3)).view(-1, 3).unbind(1)
    codes = torch.stack((a, (a >> 6) | (b << 2), (b >> 4) | (c << 4), c >> 2), dim=1)
    return ((codes.flatten()[:count] & 63).float() - 32) * scale


@torch.no_grad()
def pack(model, *, bits):
    """Freeze the current scales without running any validation images through observers."""
    weights, activations = {}, {}
    for name, layer in model.named_modules():
        act = getattr(layer, "activation_post_process", None)
        if isinstance(act, aq.FakeQuantizeBase):
            activations[name] = (act.scale.item(), act.zero_point.item())
        if hasattr(layer, "weight_fake_quant"):
            # Fold BatchNorm as in the Conv-BN-ReLU QAT forward pass.
            linear = layer.to_float()[0] if isinstance(layer, nn.Conv2d) else layer
            quant = layer.weight_fake_quant
            if bits not in (4, 6) or quant.quant_max - quant.quant_min + 1 != 1 << bits:
                raise ValueError("Model precision does not match the requested export")
            scale = quant.scale.item()
            if bits == 4:
                packed = torch.quantize_per_tensor(linear.weight.flatten(), scale, 8, torch.quint4x2)
            else:
                packed = (pack6(linear.weight, scale), scale)
            weights[name] = (packed, linear.bias.detach().clone())
    return dict(architecture=architecture_of(model), weights=weights, activations=activations, bits=bits)


@torch.no_grad()
def load(state, *, bits):
    """Unpack once on CPU. Apply fixed activation grids, including after skip concatenation."""
    if state.get("bits", 4) != bits:
        raise ValueError("Checkpoint precision mismatch")
    with torch.random.fork_rng(devices=[]):
        model = initialize(quantized=True, architecture=state["architecture"]).eval()
    if isinstance(model, MiniUNet):
        model.fuse(qat=False)
    for name, (packed, bias) in state["weights"].items():
        layer = model.get_submodule(name)
        linear = layer[0] if isinstance(layer, nn.Sequential) else layer
        values = packed.dequantize() if bits == 4 else unpack6(*packed, linear.weight.numel())
        linear.weight.copy_(values.view_as(linear.weight))
        linear.bias.copy_(bias)
    for name, (scale, zero) in state["activations"].items():
        layer = model.get_submodule(name)
        if isinstance(layer, nn.quantized.FloatFunctional):
            layer = layer.activation_post_process
        layer.register_forward_hook(
            lambda m, x, y, s=scale, z=zero: torch.fake_quantize_per_tensor_affine(y, s, z, 0, (1 << bits) - 1)
        )
    return model.eval()
