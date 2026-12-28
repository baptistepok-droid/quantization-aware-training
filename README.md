# Quantization-aware training on CIFAR-10

How much test accuracy does quantization-aware training (QAT) recover over
post-training quantization (PTQ) as precision drops from 8 to 4 bits?

This project studies the approach of Jacob et al. (CVPR 2018),
[*Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*](https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf).
We compare two CIFAR-10 classifiers, a two-hidden-layer MLP and a small U-Net
with skip connections and a classification head. We also test how the gradient
used for rounding affects QAT.

**At 4 bits, QAT recovers about 9.9 percentage points over PTQ on the U-Net
and 3.3 points on the MLP.** At 8 bits, PTQ and QAT are both within 0.2
points of the FP32 baseline on each architecture.

## Learn PTQ and QAT in two notebooks

The notebooks walk through the quantization steps on the MLP. They use short
teaching examples. The scripts below run the fixed 13-epoch poster experiments.

1. [Post-training quantization](notebooks/post_training_quantization.ipynb)
   trains an FP32 model, inserts observers, calibrates activation ranges on
   1,000 training images and converts the model to INT8. Inspect the integer
   weight codes, reconstructed weights, accuracy and file size.
2. [Quantization-aware training](notebooks/quantization_aware_training.ipynb)
   shows where fake quantizers enter the model and how they simulate rounding
   while the optimizer updates FP32 weights. Inspect the converted INT8 model
   and evaluate it on the test set.

## Install dependencies and download CIFAR-10

The repository excludes the dataset and model checkpoints. After cloning,
run these commands from the **repository root** in the Python environment
you use for the notebooks.

```powershell
python -m pip install -r requirements.txt
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', download=True)"
```

Torchvision downloads and extracts both the training and test sets into
`data/cifar-10-batches-py/`, where the notebooks and training scripts look
for them. This step does not start training. If the files are already present
and valid, Torchvision reuses them.

On a fresh clone, follow [Reproduce the poster from scratch](#reproduce-the-poster-from-scratch)
to generate the checkpoints and result CSVs before running `python summarize.py`.

## Read the saved results

If the per-seed CSVs are already in `results/cifar10/`, this command prints
the accuracy, size and STE ablation tables without loading CIFAR-10 or training.

```powershell
python summarize.py
```

![CIFAR-10 test accuracy versus serialized model size for U-Net and MLP](output/pdf/cifar10_accuracy_vs_size.png)

Mean top-1 test accuracy (%) over seeds **0, 1 and 2**. Size is the serialized
checkpoint size in decimal kB, rounded to the nearest kB. PTQ and QAT have the
same file size at each precision.

| Model | Precision | Size (kB) | FP32 | PTQ | QAT (STE) |
|---|---|---:|---:|---:|---:|
| U-Net | FP32 | 406 | 76.85 | — | — |
| U-Net | INT8 | 109 | — | 76.77 | 76.75 |
| U-Net | INT6 | 78 | — | 75.65 | 76.33 |
| U-Net | INT4 | 54 | — | 59.74 | 69.61 |
| MLP | FP32 | 1,276 | 52.99 | — | — |
| MLP | INT8 | 324 | — | 52.94 | 52.82 |
| MLP | INT6 | 242 | — | 52.23 | 52.47 |
| MLP | INT4 | 163 | — | 43.16 | 46.43 |

**INT8** uses PyTorch quantized CPU operators. **INT6 and INT4** use packed
weights and simulated activation quantization with FP32 arithmetic. The figure
measures storage and accuracy. It does not measure inference speed.

## Reproduce the poster from scratch

Run the scripts in order so the 6-bit and 4-bit experiments can reuse the
FP32 checkpoints created by the 8-bit experiment.

```powershell
python -u finetune.py
python -u int6.py
python -u int4.py
python summarize.py
python plot_size.py
python plot_precision.py
```

[plot_size.py](plot_size.py) recreates the accuracy-versus-size figure above.
[plot_precision.py](plot_precision.py) produces the grouped bar chart.
Both read the saved CSVs and write PDF, PNG and SVG files to `output/pdf/`.

### Experimental protocol

- **Data.** The split is fixed across all runs. We use 45,000 training images,
  5,000 validation images and the 10,000 official test images. The calibration
  set contains 100 training examples per class.
- **Shared start.** Each seed trains for 10 FP32 epochs with Adam, a learning
  rate of 0.001 and batches of 128. Both branches start from the same weights
  and sampler state, with a fresh Adam optimizer at 0.0001 for epochs 11–13.
- **FP32 and PTQ.** Continue in floating point for three epochs. Evaluate the
  FP32 model, then calibrate and quantize that same epoch-13 model for PTQ.
- **QAT.** Simulate quantization during the three fine-tuning epochs. Freeze
  observers for epoch 13. Validate and test with hard quantization.
- **Selection.** Validation scores are logged. Every test score uses the final
  epoch, with no early stopping or best-checkpoint selection.

The scripts default to both models. Add `--model simple` for the MLP or
`--model miniunet` for the U-Net. The run directories are `fixed_13_epochs`
(INT8), `fixed_13_epochs_int6` and `fixed_13_epochs_int4`. Each contains
`<model>/seed_<n>/runs.csv` and a model-level `summary.csv` under
`results/cifar10/`. Weights use the same structure under `checkpoints/cifar10/`.

## Ablation of the straight-through estimator (STE)

Rounding has zero derivative almost everywhere. How does the choice of
gradient during training affect test accuracy? **STE and Hybrid** both use
hard rounding in the forward pass and at evaluation. They share the same
seeds, epoch-10 checkpoints and minibatch order.

- **STE** passes the gradient through rounding unchanged inside the quantization range.
- **Hybrid** uses the derivative of `g(g(u))`, where `g(u) = u − sin(2πu)/(2π)`
  and `u` is the clipped input measured in quantization steps.

After the main experiments, run Hybrid at all three precisions. The script
reuses the STE scores from the main QAT runs and skips completed seeds.

```powershell
python -u ablation.py --method hybrid --bits 4 6 8
python summarize.py
```

To run only the missing INT8 experiments, use the following command instead.

```powershell
python -u ablation.py --method hybrid --bits 8
```

| Model | Precision | STE (%) | Hybrid (%) |
|---|---|---:|---:|
| U-Net | INT8 | 76.75 | — |
| U-Net | INT6 | 76.33 | 75.82 |
| U-Net | INT4 | 69.61 | 68.99 |
| MLP | INT8 | 52.82 | 52.25 |
| MLP | INT6 | 52.47 | 52.68 |
| MLP | INT4 | 46.43 | 45.32 |

A dash in the ablation table marks a result without three completed seeds
when this table was recorded. Run `python summarize.py` for the latest counts
and means. Per-seed scores and differences from STE are stored in
`results/cifar10/ablation_hybrid/int{4,6,8}/<model>/seed_<n>/paired.csv`.
