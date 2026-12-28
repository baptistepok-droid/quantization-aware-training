"""CIFAR-10 helpers and CPU training, adapted from hkproj/quantization-notes."""

import argparse
import csv
import io
from copy import copy, deepcopy
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.ao import quantization as aq
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms

from model import MiniUNet, VerySimpleNet, QuantizedVerySimpleNet

ROOT = Path(__file__).resolve().parent
SEED = 0
BATCH_SIZE = 10
EPOCHS = 1
CALIBRATION_SIZE = 1000
OUT = ROOT / "results/cifar10"
CHECKPOINTS = ROOT / "checkpoints/cifar10"
MODELS = {"simple": "VerySimpleNet", "miniunet": "MiniUNet"}


def model_dir(base, architecture):
    return base if architecture == "simple" else base / architecture


def architecture_of(net):
    return "miniunet" if isinstance(net, MiniUNet) else "simple"


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    for folder in (CHECKPOINTS, OUT):
        for arch in MODELS:
            model_dir(folder, arch).mkdir(parents=True, exist_ok=True)


def get_loaders(batch_size=BATCH_SIZE, *, validation=False):
    """With validation=True, return train, validation, calibration and test loaders."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    trainset = datasets.CIFAR10(ROOT / "data", train=True, download=True, transform=transform)
    testset = datasets.CIFAR10(ROOT / "data", train=False, download=True, transform=transform)
    rng = torch.Generator().manual_seed(SEED)
    if validation:
        tr, val = split_indices(trainset.targets)
        val_loader = DataLoader(_subset(trainset, val), batch_size=100)
        trainset = _subset(trainset, tr)
        sampler = SubsetRandomSampler(range(len(trainset)), generator=rng)
        train_loader = DataLoader(trainset, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, generator=rng)
    calibration_loader = DataLoader(_subset(trainset, range(CALIBRATION_SIZE)), batch_size=100)
    test_loader = DataLoader(testset, batch_size=100)
    if validation:
        return train_loader, val_loader, calibration_loader, test_loader
    return train_loader, calibration_loader, test_loader


def _subset(dataset, indices):
    """Keep torchvision's CIFAR10 interface, including classes, targets and transforms."""
    subset = copy(dataset)
    indices = list(map(int, indices))
    subset.data = dataset.data[indices]
    subset.targets = [dataset.targets[i] for i in indices]
    return subset


def split_indices(targets, split_seed=2026, val_per_class=500):
    labels = torch.as_tensor(targets)
    rng = torch.Generator().manual_seed(split_seed)
    train_parts, val_parts = [], []
    for label in range(10):
        ids = torch.where(labels == label)[0]
        ids = ids[torch.randperm(len(ids), generator=rng)]
        val_parts.append(ids[:val_per_class])
        train_parts.append(ids[val_per_class:])
    # Interleave classes so the first 1,000 training images balance calibration.
    return torch.stack(train_parts, dim=1).flatten(), torch.cat(val_parts)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train(train_loader, net, epochs=EPOCHS, name=None, *, val_loader=None,
          patience=2, monitor="val_accuracy", lr=0.001, seed=SEED, return_history=False,
          log_dir=None, optimizer=None, qat_eval=None):
    """With patience=None, log validation and keep the last epoch.

    Otherwise a validation loader enables early stopping and best-epoch restoration.
    Pass seed=None to continue the sampler sequence with an existing optimizer.
    QAT validation uses an INT8 copy by default or the supplied qat_eval function.
    Set return_history=True to receive (model, list of epoch metrics).
    """
    if monitor not in ("val_accuracy", "val_loss") or (patience is not None and patience < 1) or epochs < 1:
        raise ValueError("Use val_accuracy or val_loss, with positive epochs and patience.")
    generator = getattr(getattr(train_loader, "sampler", None), "generator", None)
    if generator is not None and seed is not None:
        generator.manual_seed(seed)
    if optimizer is None:
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    early_stop = val_loader is not None and patience is not None
    qat = any(isinstance(m, aq.FakeQuantizeBase) for m in net.modules())
    history, steps = [], []
    best, best_score, wait = None, float("-inf"), 0
    if name:
        folder = Path(log_dir) if log_dir else model_dir(OUT, architecture_of(net))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"history_{name}.csv"
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        net.train()
        if qat and epoch >= int(0.7 * epochs) + 1:
            net.apply(aq.disable_observer)
        loss_sum = correct = total = 0
        for step, (x, y) in enumerate(train_loader, 1):
            if isinstance(net, MiniUNet):
                x = x.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total += len(y)
            correct += (logits.detach().argmax(1) == y).sum().item()
            loss_sum += loss.item() * len(y)
            if name and val_loader is None and (step % 500 == 0 or step == len(train_loader)):
                steps.append(dict(epoch=epoch, step=step, samples=total, train_loss=loss_sum / total,
                                  train_accuracy=correct / total, elapsed_s=round(perf_counter()-start, 2)))
                write_csv(path, steps)

        row = dict(epoch=epoch, train_loss=loss_sum / total, train_accuracy=correct / total)
        if val_loader is not None:
            evaluation = (qat_eval or convert)(net) if qat else net
            row["val_loss"], row["val_accuracy"] = validate(evaluation, val_loader)
        if early_stop:
            score = row[monitor] if monitor == "val_accuracy" else -row[monitor]
            if score > best_score:
                best, best_score, wait = deepcopy(net.state_dict()), score, 0
            else:
                wait += 1
        row["seconds"] = round(perf_counter() - start, 2)
        history.append(row)
        if name and val_loader is not None:
            write_csv(path, history)
        print(f"Epoch {epoch}/{epochs} | train {row['train_accuracy']:.2%}" +
              (f" | val {row['val_accuracy']:.2%}" if val_loader is not None else "") +
              (f" | wait {wait}/{patience}" if early_stop else ""))
        if early_stop and wait >= patience:
            break
    if best is not None:
        net.load_state_dict(best)
    net.eval()
    return (net, history) if return_history else net


@torch.inference_mode()
def validate(net, loader):
    net.eval()
    loss = correct = total = 0
    for x, y in loader:
        logits = net(x)
        loss += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return loss / total, correct / total


@torch.inference_mode()
def test(model, test_loader):
    model.eval()
    correct = total = 0
    for x, y in test_loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return correct, total


def print_size_of_model(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size = buffer.tell() / 1000
    print(f"Serialized state dict: {size:.2f} kB")
    return size


def initialize(quantized=False, architecture="simple", *, seed=SEED):
    torch.manual_seed(seed)
    if architecture == "miniunet":
        return MiniUNet().to(memory_format=torch.channels_last)
    if architecture != "simple":
        raise ValueError(f"Unknown architecture: {architecture}")
    return QuantizedVerySimpleNet() if quantized else VerySimpleNet()


def _quantizable(net, qat):
    if type(net) is VerySimpleNet:
        wrapped = QuantizedVerySimpleNet(net.linear1.out_features, net.linear2.out_features)
        wrapped.load_state_dict(net.state_dict())
        return wrapped
    model = deepcopy(net).train(qat)
    if isinstance(model, MiniUNet):
        model.fuse(qat=qat)
    return model


def prepare_ptq(net):
    model = _quantizable(net, False)
    model.qconfig = aq.default_qconfig
    return aq.prepare(model.eval())


@torch.no_grad()
def calibrate(prepared, calibration_loader):
    prepared.eval()
    for x, _ in calibration_loader:
        prepared(x)


def prepare_qat(net, qconfig=None):
    net = _quantizable(net, True)
    # default_qconfig contains observers only. QAT requires actual fake quantizers.
    net.qconfig = qconfig or aq.default_qat_qconfig
    model = aq.prepare_qat(net.train())
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            if not isinstance(getattr(layer, "weight_fake_quant", None), aq.FakeQuantizeBase):
                raise RuntimeError("Missing weight fake quantizer")
    return model


def convert(prepared):
    model = aq.convert(prepared.eval())
    quantized = torch.ao.nn.quantized
    expected = sum(isinstance(m, (nn.Linear, nn.Conv2d)) for m in prepared.modules())
    layers = [m for m in model.modules() if isinstance(m, (quantized.Linear, quantized.Conv2d))]
    if len(layers) != expected or any(m.weight().dtype != torch.qint8 for m in layers):
        raise RuntimeError(f"Expected {expected} INT8 layers")
    return model


def report(name, model, test_loader):
    correct, total = test(model, test_loader)
    print(f"{name.upper()} | test top-1 {correct / total:.2%} ({correct}/{total})")
    size = print_size_of_model(model)
    arch = architecture_of(model)
    torch.save(model.state_dict(), model_dir(CHECKPOINTS, arch) / f"{name}.pt")
    row = dict(method=name.upper(), seed=SEED, epochs=EPOCHS, batch_size=BATCH_SIZE,
               correct=correct, total=total, accuracy=correct / total, size_kb=size,
               engine=torch.backends.quantized.engine, torch_version=str(torch.__version__))
    with (model_dir(OUT, arch) / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    return row


def run(architecture, loaders, method="all"):
    train_loader, calibration_loader, test_loader = loaders
    net = initialize(architecture=architecture)
    print(f"{MODELS[architecture]} | {sum(p.numel() for p in net.parameters()):,} parameters")
    if method in ("all", "ptq"):
        train(train_loader, net, name="fp32")
        report("fp32", net, test_loader)
        prepared = prepare_ptq(net)
        calibrate(prepared, calibration_loader)
        report("ptq", convert(prepared), test_loader)
    if method in ("all", "qat"):
        prepared = prepare_qat(initialize(quantized=True, architecture=architecture))
        train(train_loader, prepared, name="qat")
        report("qat", convert(prepared), test_loader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["all", "ptq", "qat"], default="all")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="simple")
    args = parser.parse_args()
    setup()
    loaders = get_loaders()
    for architecture in MODELS if args.model == "all" else [args.model]:
        run(architecture, loaders, args.method)


if __name__ == "__main__":
    main()
