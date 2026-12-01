# ME-Sal

Code for **"ME-Sal: Efficient Saliency Prediction with an MLP Decoder and Two-Stage Distillation"** (paper under review).

ME-Sal (MLP-decoder Efficient Saliency prediction) combines a multi-layer perceptron (MLP) decoder on an EEEA-Net-C2 encoder with two-stage distillation. In Stage 1, self-pseudoknowledge distillation (Self-PKD) trains an EfficientNet-B4 MLP-decoder network jointly with an EfficientNet-B4 CNN-decoder teacher. In Stage 2, this network becomes a fixed knowledge distillation (KD) teacher for the compact model. With EEEA-Net-C2, the MLP decoder reduces computation, parameters, and CPU latency by 1.70, 1.24, and 2.03 times against a CNN decoder, mainly by decoding at 1/8 resolution. Over three runs under one student training protocol, ME-Sal reaches a CC of 0.9077 ± 0.0003, against 0.8980 ± 0.0007 for KD from an earlier teacher. ME-Sal-U adds unlabeled MS-COCO images and a fixed four-teacher ensemble; it is within 0.001 of Semi-PKD on the SALICON test server (CC 0.914 against 0.913, KLD 0.192 against 0.191), with a lower NSS. At inference, ME-Sal-U is the same network as ME-Sal (3.68 M parameters, 1.05 GMac).

<p align="center"><img src="assets/workflow.png" width="90%" alt="ME-Sal training"></p>

*Two-stage training. Stage 1 (Self-PKD) trains an EfficientNet-B4 CNN-decoder teacher and an EfficientNet-B4 MLP-decoder student jointly. In Stage 2 (KD), the Stage 1 student is a fixed teacher for the EEEA-Net-C2 student (ME-Sal).*

<p align="center"><img src="assets/mlp_decoder.png" width="90%" alt="MLP decoder"></p>

*MLP decoder. The 1/8, 1/16, and 1/32 features are projected to 128 channels by per-pixel linear layers, upsampled to 1/8, concatenated, fused and predicted by two point-wise (1×1) layers, and upsampled to H × W. A fixed Gaussian blur smooths the output at inference.*

## Results

**Decoder cost with EEEA-Net-C2** (384 × 384, batch 1; RTX 3090 GPU and Ryzen 5 2600 CPU; CC on SALICON validation, one run, seed 3408). Across five backbones, a CNN decoder gives 1.95–2.39 times the CPU latency of the MLP decoder. Decoder controls trace the CPU saving mainly to decoding at 1/8 of the input resolution.

| Decoder | Params (M) | GMac | GPU latency (ms) | CPU latency (ms) | CPU energy (J) | CC↑ |
|:--------|-----------:|-----:|-----------------:|-----------------:|---------------:|-------:|
| CNN     | 4.57       | 1.79 | 10.77            | 83.88            | 4.53           | 0.8986 |
| MLP     | 3.68       | 1.05 | 9.67             | 41.25            | 2.28           | 0.8987 |

**Controlled comparison on SALICON validation** (EfficientNet-B4 teacher, EEEA-Net-C2 MLP student; mean ± standard deviation over seeds 3408–3410, per image on all 5,000 validation images). Time is the student training time per run on one RTX 3090 GPU; it excludes the fixed teachers of KD and ME-Sal (one Stage 1 run of about 133 min for ME-Sal).

| Method                        | CC↑             | KLD↓            | NSS↑            | SIM↑            | AUC↑            | Time (min) |
|:------------------------------|:---------------:|:---------------:|:---------------:|:---------------:|:---------------:|-----------:|
| No distillation               | 0.8980 ± 0.0011 | 0.2060 ± 0.0012 | 1.9164 ± 0.0050 | 0.7894 ± 0.0011 | 0.8697 ± 0.0002 | 37         |
| KD                            | 0.8980 ± 0.0007 | 0.2124 ± 0.0026 | 1.9226 ± 0.0035 | 0.7908 ± 0.0009 | 0.8692 ± 0.0001 | 51         |
| KD (protocol-matched teacher) | 0.9025 ± 0.0008 | 0.2040 ± 0.0025 | 1.9273 ± 0.0037 | 0.7963 ± 0.0007 | 0.8702 ± 0.0002 | 51         |
| PKD                           | 0.9040 ± 0.0013 | 0.1993 ± 0.0010 | 1.9298 ± 0.0032 | 0.7970 ± 0.0018 | 0.8707 ± 0.0003 | 79         |
| Single-stage distillation     | 0.9019 ± 0.0003 | 0.2010 ± 0.0026 | 1.9349 ± 0.0030 | 0.7949 ± 0.0006 | 0.8704 ± 0.0002 | 184        |
| ME-Sal                        | 0.9077 ± 0.0003 | 0.1898 ± 0.0002 | 1.9394 ± 0.0016 | 0.8003 ± 0.0004 | 0.8714 ± 0.0001 | 52         |

With the Stage 2 teacher as the experimental unit, students of three Self-PKD teachers exceed those of three teachers trained alone by 0.0050 CC (95% CI 0.0039 to 0.0061). This transfer is shown for Stage 1 teachers of the original sparse-update schedule (see [Stage 1](#stage-1-self-pkd)); with standard gradient accumulation, Self-PKD still improves the Stage 2 teacher, but the student gain is not Holm-significant.

**ME-Sal-U on SALICON validation** (mean ± standard deviation over seeds 3414–3416). The control uses one teacher and unlabeled images at 288 × 384. Semi-PKD is its published checkpoint evaluated with the same code.

| Metric | Control         | ME-Sal-U        | Semi-PKD |
|:-------|:---------------:|:---------------:|:--------:|
| CC↑    | 0.9122 ± 0.0001 | 0.9151 ± 0.0001 | 0.9142   |
| KLD↓   | 0.1822 ± 0.0003 | 0.1760 ± 0.0002 | 0.1767   |
| NSS↑   | 1.9533 ± 0.0001 | 1.9567 ± 0.0008 | 1.9826   |
| SIM↑   | 0.8041 ± 0.0001 | 0.8070 ± 0.0002 | 0.8054   |
| AUC↑   | 0.8723 ± 0.0000 | 0.8729 ± 0.0000 | 0.8735   |

**SALICON test set** (official server; latency at the native input size, batch 1). ME-Sal and ME-Sal-U are the same network at inference (one latency). Their maps use 12-bit levels with a floor of one level, which affects IG and KLD; with 8-bit levels, the IG of ME-Sal is 0.853 and its KLD 0.269. ME-Sal-U is within 0.001 of Semi-PKD on CC and KLD, with a lower NSS and sAUC. See the paper for all compared models.

| Model    | Params (M) | sAUC↑ | IG↑   | NSS↑  | CC↑   | AUC↑  | SIM↑  | KLD↓  | Input (H × W) | GPU (ms)   | CPU (ms)   |
|:---------|-----------:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-------------:|:----------:|:----------:|
| Semi-PKD | 4.5        | 0.748 | 0.913 | 2.021 | 0.913 | 0.870 | 0.799 | 0.191 | 288 × 384     | 10.1 ± 0.5 | 44.5 ± 2.7 |
| ME-Sal   | 3.7        | 0.745 | 0.902 | 1.978 | 0.906 | 0.868 | 0.801 | 0.208 | 384 × 384     | 9.7 ± 0.4  | 41.3 ± 3.2 |
| ME-Sal-U | 3.7        | 0.747 | 0.923 | 1.992 | 0.914 | 0.870 | 0.809 | 0.192 | 384 × 384     | 9.7 ± 0.4  | 41.3 ± 3.2 |

<p align="center"><img src="assets/latency_cc.png" width="60%" alt="CC against CPU latency"></p>

*CC on the SALICON test set against CPU latency (Ryzen 5 2600, batch 1, native input size of each model). ME-Sal-U (CC 0.914) has the latency of ME-Sal and is not plotted.*

<p align="center"><img src="assets/qualitative.jpg" width="95%" alt="Qualitative examples"></p>

*Two selected SALICON validation images. GT is the ground truth; Teacher is the EfficientNet-B4 Stage 2 teacher; CNN and MLP are EEEA-Net-C2 with a CNN or an MLP decoder, trained without distillation.*

## Installation

The paper runs (controlled comparison, ME-Sal-U, evaluation, latency) used Python 3.11.11, CUDA 11.8, PyTorch 2.0.1, and TorchVision 0.15.2:

```
git clone https://github.com/chakkritte/ME-Sal/
cd ME-Sal
conda create -n mesal python=3.11
conda activate mesal
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-pt2.txt --no-cache-dir
```

The earlier PyTorch 1.10.2 environment (Python 3.6.13) uses `requirements.txt`.

Datasets go in `data/` (the default `--dataset_dir`). SALICON is used for training; MIT1003, CAT2000, OSIE, PASCAL-S, and DUT-OMRON for zero-shot evaluation. Each dataset has the same layout:

```
data/
  salicon/   fixations/  saliency/  stimuli/
  mit1003/   cat2000/  osie/  pascals/  dutomron/   (same three folders)
```

Model names: `<backbone>` for the CNN decoder and `<backbone>_mlp` for the MLP decoder, with `<backbone>` in `efb4` (EfficientNet-B4), `eeeac2` (EEEA-Net-C2), `ofa595`, `mbv3`, and `ghostnet`. Checkpoints are not included in this repository.

## Training

Stage 1 and Stage 2 use Adam with a cosine schedule, 25 epochs, and the default `--learning_rate` (every student trains at 0.001). `S` is a seed and `<...>` a path to fill in.

### Stage 1: Self-PKD

EfficientNet-B4 CNN-decoder teacher and EfficientNet-B4 MLP-decoder student, 16-image mini-batches and four accumulation steps:

```
python main.py --teacher efb4 --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --seed S --model_val_path <stage1_ckpt>
```

With the default `--accum_fix 0`, the script zeroes the gradients at every mini-batch and updates on every fourth one, so only a quarter of the mini-batches is used. The paper calls this the sparse-update schedule; the Stage 2 teacher of ME-Sal and the three-seed Stage 1 study use it. `--accum_fix 1` gives standard gradient accumulation. The same network trained alone uses `--mode nokd --student efb4_mlp`.

### Stage 2: ME-Sal

The key `student` of the Stage 1 checkpoint is the fixed teacher; W<sub>ts</sub> = 0.9 (`--alpha`):

```
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path <stage1_ckpt> --alpha 0.9 --batch_size 64 --no_epochs 25 --seed S --model_val_path <ckpt>
```

The ME-Sal checkpoint holds the student under the key `student` and the Stage 2 teacher under `teacher`. The controlled comparison uses seeds 3408–3410. The single ME-Sal run submitted to the SALICON test server is an earlier checkpoint trained with `--alpha 0.8`. Without distillation: `python main.py --mode nokd --student eeeac2_mlp --batch_size 64 --no_epochs 25 --seed S --model_val_path <ckpt>`.

### ME-Sal-U

Stage 2 with 123,403 unlabeled MS-COCO images (`unlabeled2017`, no image ID shared with SALICON; `<mscoco_dir>/unlabeled2017`). The teacher of both the labeled and the unlabeled phase is the fixed mean of four Self-PKD Stage 2 teachers (EfficientNet-B4 MLP decoder, key `student` of each Stage 1 checkpoint):

- T0: the Stage 2 teacher of ME-Sal (an earlier Stage 1 checkpoint, sparse-update schedule).
- T1–T3: the Stage 1 command above with seeds 3407, 3408, and 3409 (sparse-update schedule).

Training (seeds 3414, 3415, 3416), with AdamW, float32 losses, gradient clipping at 1.0, bfloat16 autocast, and unlabeled inputs at 384 × 384:

```
python vKD-w-semi.py --teacher efb4_mlp --student eeeac2_mlp --alpha 0.9 --batch_size 64 --model_salicon_path T0 --teacher_ckpts T0,T1,T2,T3 --unlabel mscoco-u --unlabel_path <mscoco_dir> --unl_hw 384 384 --fp32_loss 1 --grad_clip 1.0 --amp bf16 --fix_seed 1 --no_epochs 25 --seed S --model_val_path <ckpt>
```

The control drops `--teacher_ckpts` and `--unl_hw` (teacher T0 alone, unlabeled images at 288 × 384). `--fix_seed 1` is required for `--seed` to take effect in `vKD-w-semi.py`; GPU training is not bit-deterministic, so a rerun with the same seed differs slightly. Use `--amp bf16`: with the default float16 autocast, the student output can underflow to zero and the KLD gradient explodes. One ME-Sal-U run takes about 10.4 h on one RTX 3090 GPU.

## Evaluation

Per image on the full SALICON validation split (5,000 images):

```
python eval_full.py --model eeeac2_mlp --ckpt <ckpt> --key student --dataset salicon --out_dir <out>
python eval_ens.py  --model eeeac2_mlp --ckpt <ckpt> --key student --dataset salicon --out_dir <out>
```

`eval_ens.py` also takes a comma-separated list of checkpoints (mean map) and `--input_hw`; for one checkpoint at 384 × 384 it equals `eval_full.py`. Zero-shot evaluation uses `eval_xdata.py` and `calib_xdata.py`, and saliency-guided cropping `crop_eval.py`.

**Latency and energy** (batch 1, 384 × 384, one process per model). CPU energy is read from the RAPL package counter, which needs read permission on `/sys/class/powercap/intel-rapl:0/energy_uj`.

```
# GPU: 50 warm-up passes, 5 trials of 500 synchronized passes, GMac with ptflops
python bench_latency.py --models eeeac2_mlp --size 384 384 --device cuda --idle_s 10 --pause_s 2 --warmup 50 --iters 500 --trials 5 --macs 1 --out_json <out>.json
# CPU, 6 threads: 10 warm-up passes, 5 trials of 100 passes
CUDA_VISIBLE_DEVICES= python bench_latency.py --models eeeac2_mlp --size 384 384 --device cpu --idle_s 10 --pause_s 2 --threads 6 --warmup 10 --iters 100 --trials 5 --slow_ms 1000 --slow_iters 20 --macs 0 --out_json <out>.json
```

**SALICON test maps.** Maps are written at 480 × 640, scaled by their maximum, and stored with 12-bit levels and a floor of one level:

```
python gen_test.py --model eeeac2_mlp --ckpt <ckpt> --key student --bits 16 --out_dir <out16>
python requant_test.py --src <out16>/maps --bits 12 --out_dir <out12>
```

`<out12>/submission.zip` is uploaded to the SALICON server. The ME-Sal-U submission is the seed with the median validation CC (3415).

The [script](script/) folder holds the original single-run commands of other experiments (single-stage distillation `onestage.py`, PKD and KD baselines, W<sub>ts</sub> sweeps `main-w.py` and `vKD-w.py`).

## Citation

```
@article{umer2026mesal,
  author  = {Umer, Ayaz and Termritthikun, Chakkrit and Suwanwimolkul, Suwichaya and Gao, Lei and Lee, Ivan},
  title   = {{ME-Sal}: Efficient Saliency Prediction with an {MLP} Decoder and Two-Stage Distillation},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgments

This code builds on [PKD](https://github.com/chakkritte/PKD) ([paper](https://doi.org/10.1109/TII.2022.3153365)), [Semi-PKD](https://doi.org/10.1016/j.icte.2024.11.004), [SalNAS](https://doi.org/10.1016/j.engappai.2024.109030), [EEEA-Net](https://github.com/chakkritte/EEEA-Net), [EML-NET-Saliency](https://github.com/SenJia/EML-NET-Saliency), [SimpleNet](https://github.com/samyak0210/saliency), and [MSI-Net](https://github.com/alexanderkroner/saliency).

## License

Apache-2.0 License (see [LICENSE](LICENSE)).
