# ME-Sal: Efficient Saliency Prediction with an MLP Decoder and Two-Stage Distillation

This is the official implementation of **ME-Sal (MLP-decoder Efficient Saliency prediction)**, a compact saliency prediction model that combines a multi-layer perceptron (MLP) decoder with two-stage distillation, by [Chakkrit Termritthikun](https://chakkritte.github.io/cv/) and co-authors (IEEE Transactions on Multimedia manuscript).

<p align="center">
  <img src="img/ME-Sal.png" alt="ME-Sal">
</p>

**This code is based on the implementation of [PKD](https://github.com/chakkritte/PKD), [EML-NET-Saliency](https://github.com/SenJia/EML-NET-Saliency), [SimpleNet](https://github.com/samyak0210/saliency), [MSI-Net](https://github.com/alexanderkroner/saliency), and [EEEA-Net](https://github.com/chakkritte/EEEA-Net).**

## Overview

- **MLP decoder.** An all-MLP decoder adapted from SegFormer replaces the CNN decoder of the FCN encoder-decoder framework. It projects three encoder scales (1/8, 1/16, 1/32) with per-pixel linear layers, upsamples them to 1/8, and fuses and predicts with point-wise (1×1) layers; a fixed Gaussian blur smooths the output at inference. Across five backbones, its CPU latency is 1.95-2.39 times lower than that of a CNN decoder. With the EEEA-Net-C2 backbone, it reduces computational complexity, parameters, and CPU energy per image by 1.70, 1.24, and 1.99 times, with no significant CC difference over three training runs, and it is equivalent in CC to a three-scale CNN decoder within ±0.003 over six runs. Decoder controls trace the CPU saving mainly to decoding at 1/8 of the input resolution: a CNN decoder at 1/8 is within 10% of the CPU latency of the MLP decoder, and a depthwise separable CNN decoder at up to twice the input resolution with similar multiply-adds is 2.0 times slower.
- **Stage 1: Self-PKD.** An EfficientNet-B4 teacher with a CNN decoder and an EfficientNet-B4 student with an MLP decoder are trained jointly with the PKD loss. Over three seeds, the Self-PKD student reaches a CC of 0.9114 ± 0.0001, against 0.9078 ± 0.0002 for the same network trained alone with the same protocol.
- **Stage 2: KD.** The Stage 1 student is used as a fixed teacher for a compact EEEA-Net-C2 student with an MLP decoder. This student is ME-Sal (3.68 M parameters, 1.05 GMac).
- **ME-Sal-U.** Stage 2 of ME-Sal with 123,403 additional unlabeled MS-COCO images (unlabeled2017) and a fixed mean of four Self-PKD teachers. At inference it is the same network as ME-Sal. See [ME-Sal-U](#me-sal-u-unlabeled-images).
- **Evaluation.** SALICON (validation split and official test server), zero-shot transfer to MIT1003, CAT2000, OSIE, PASCAL-S, and DUT-OMRON (raw and calibrated metrics, including shuffled AUC), and a saliency-guided cropping test scored against human fixations.

## Environment

The runs of Tables I-III (including ME-Sal-U), the three-seed Stage 1 studies, the three-seed W<sub>ts</sub> runs, the decoder controls, the evaluation, and all latency and energy measurements used:
 - Python 3.11.11, CUDA 11.8, PyTorch 2.0.1, TorchVision 0.15.2
 - one NVIDIA GeForce RTX 3090 GPU and an AMD Ryzen 5 2600 CPU

The Stage 2 teacher of ME-Sal, the single ME-Sal run submitted to the SALICON test server, and the single-run Stage 1 W<sub>ts</sub> sweep used:
 - Ubuntu 20.04.4 LTS, Python 3.6.13, CUDA 11.6, PyTorch 1.10.2, TorchVision 0.11.3
 - two NVIDIA GeForce RTX 3060 GPUs

### Cloning source code

```
git clone https://github.com/chakkritte/ME-Sal/
cd ME-Sal
mkdir data
```

## The dataset folder structure:

```
ME-Sal
|__ data
    |_ salicon
      |_ fixations
      |_ saliency
      |_ stimuli
    |_ mit1003
      |_ fixations
      |_ saliency
      |_ stimuli
    |_ cat2000
      |_ fixations
      |_ saliency
      |_ stimuli
    |_ pascals
      |_ fixations
      |_ saliency
      |_ stimuli
    |_ dutomron
      |_ fixations
      |_ saliency
      |_ stimuli
    |_ osie
      |_ fixations
      |_ saliency
      |_ stimuli
```

### Creating the environment

PyTorch 2.0.1 environment (used for the controlled comparison, evaluation, and latency):
```
conda create -n mesal python=3.11
conda activate mesal
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-pt2.txt --no-cache-dir
```

The original PyTorch 1.10.2 environment (Python 3.6.13) uses `requirements.txt`.

## Model names

| **Backbone**    | **CNN decoder** | **MLP decoder** | **Transformer decoder** |
|:---------------:|:---------------:|:---------------:|:-----------------------:|
| EfficientNet-B4 | `efb4`          | `efb4_mlp`      | `efb4_tran`             |
| OFA595          | `ofa595`        | `ofa595_mlp`    | `ofa595_tran`           |
| EEEA-Net-C2     | `eeeac2`        | `eeeac2_mlp`    | `eeeac2_tran`           |
| MobileNetV3     | `mbv3`          | `mbv3_mlp`      | `mbv3_tran`             |
| GhostNet        | `ghostnet`      | `ghostnet_mlp`  | `ghostnet_tran`         |

Decoder controls with the EEEA-Net-C2 encoder (Section IV-C of the paper):

| **Name**        | **Decoder**                                                                    |
|:----------------|:-------------------------------------------------------------------------------|
| `eeeac2`        | CNN decoder on five scales (the PKD decoder)                                   |
| `eeeac2_cnn3`   | CNN decoder on the three scales of the MLP decoder                             |
| `eeeac2_cnn3dw` | `eeeac2_cnn3` with depthwise separable 3×3 convolutions                        |
| `eeeac2_cnn3lr` | three-scale CNN decoder that works at 1/8 of the input resolution with one resize |
| `eeeac2_mlpdw`  | MLP decoder with a depthwise 3×3 layer after fusion                            |

## Scripts

| **Script**        | **Purpose**                                                    | **Original single-run commands**                                             |
|:------------------|:---------------------------------------------------------------|:-----------------------------------------------------------------------------|
| `main.py`         | No distillation (`--mode nokd`), Stage 1 (Self-PKD), and PKD   | [NoKD_Table1.sh](script/NoKD_Table1.sh), [Self_PKD_Table2.sh](script/Self_PKD_Table2.sh), [PKD-stage2_Table3.sh](script/PKD-stage2_Table3.sh) |
| `vKD.py`          | Stage 2 KD (ME-Sal, and KD with any fixed teacher)             | [KD-stage2_Table3.sh](script/KD-stage2_Table3.sh)                            |
| `KD.py`           | KD baseline (teacher without Stage 1 pretraining)              | [KD-Table3-2model.sh](script/KD-Table3-2model.sh)                            |
| `onestage.py`     | Single-stage distillation, all three models trained in one loop; `--alpha1` sets the soft-loss weight of the compact student | [1stage.sh](script/1stage.sh) |
| `main-w.py`       | W<sub>ts</sub> ablation in Stage 1                             | [WeightTune_S1.sh](script/WeightTune_S1.sh)                                  |
| `vKD-w.py`        | W<sub>ts</sub> ablation in Stage 2                             | [WeightTune.sh](script/WeightTune.sh)                                        |
| `vKD-w-semi.py`   | Stage 2 with additional unlabeled data (MS-COCO, ImageNet, Food-101); ME-Sal-U | [Semi.sh](script/Semi.sh)                                    |
| `loss_r16.py`     | Float32 Stage 2 losses with an epsilon in CC (`--fp32_loss 1`) and the opt-in balanced labeled loss (`--loss_mode balanced`) | -  |
| `r16_diag.py`     | Step diagnostics and timing helpers of `vKD-w-semi.py` (`--diag`, `--bench_steps`) | -                                         |
| `eval_ens.py`     | `eval_full.py` with a comma-separated list of checkpoints (mean map) and `--input_hw`; equals `eval_full.py` for one checkpoint at 384 × 384 | - |
| `eval_full.py`    | Per-image evaluation on the full SALICON validation split      | -                                                                            |
| `eval_xdata.py`   | Zero-shot evaluation on MIT1003, CAT2000, OSIE, PASCAL-S, DUT-OMRON (incl. sAUC) | -                                                  |
| `calib_xdata.py`  | Zero-shot evaluation after per-dataset calibration (blur, exponent, center-bias weight; two-fold cross-fitting) | -                   |
| `crop_eval.py`    | Saliency-guided cropping: share of human fixations inside the crop window (`--arm model`, `center`, `oracle`, or `zoo`) | -           |
| `zoo_models.py`   | Adapters for published models with their own code, weights, and preprocessing (`crop_eval.py --arm zoo`, `gate_zoo.py`) | -        |
| `gate_zoo.py`     | Checks a `zoo_models.py` adapter on the full SALICON validation split with the metrics of `eval_full.py` | -                         |
| `bench_latency.py`| Latency and CPU/GPU energy per image (mean ± std over trials)  | -                                                                            |
| `r11_decomp.py`   | Encoder-only and decoder-only CPU latency (cached encoder features) and a `torch.profiler` table per model | -                       |
| `gen_test.py`     | SALICON test-set maps and submission zip (8- or 16-bit PNG)    | -                                                                            |
| `requant_test.py` | Re-quantizes the 16-bit test maps of `gen_test.py` to fewer levels (e.g., 12 bits) | -                                        |

Opt-in flags of `vKD-w-semi.py` (the defaults keep the 2025 behavior): `--teacher_ckpts` (comma-separated Stage 1 checkpoints; the teacher is the mean of their maps and overrides `--model_salicon_path`), `--unl_hw H W` (unlabeled input size, default 288 384), `--amp {fp16,bf16,off}` (autocast precision, default fp16 with GradScaler), `--fp32_loss 1` (losses in float32 outside autocast), `--grad_clip` (gradient-norm clipping, default off), `--fix_seed 1` (seed Python, NumPy, and PyTorch with `--seed`; default unseeded), `--diag N` (step diagnostics every N steps and a state dump before the first loss spike), and `--bench_steps K` (time K labeled and K unlabeled steps, then exit).

`crop_eval.py --arm zoo`, `gate_zoo.py`, and the latency of published models need the official code of those models, passed with `--zoo_dir` (or `--zoo` for `bench_latency.py`); this code is not part of the repository.

## Usage

The Adam optimizer is used with a cosine annealing learning-rate scheduler. `--learning_rate` (default 0.0001) is the rate of a teacher trained together with its student; every student uses 10 times this rate (0.001). Each run lasts 25 epochs on SALICON. `vKD.py` weights the teacher loss with `--alpha` (W<sub>ts</sub>, default 0.9). All Stage 2 runs of the paper use 0.9, except the single ME-Sal run submitted to the SALICON test server, which used 0.8. The [script](script/) folder holds the original single-run commands; the commands of the paper are listed in [Reproducing the TMM paper](#reproducing-the-tmm-paper).

### No distillation (CNN vs. MLP decoder)
```
python main.py --mode nokd --student eeeac2_mlp --batch_size 64 --no_epochs 25 --seed 3408 --model_val_path nokd_eeeac2_mlp_s3408.pt
python main.py --mode nokd --student eeeac2 --batch_size 64 --no_epochs 25 --seed 3408 --model_val_path nokd_eeeac2_s3408.pt
```

### Stage 1: Self-PKD on SALICON (Teacher: EfficientNet-B4 CNN, Student: EfficientNet-B4 MLP)
```
python main.py --teacher efb4 --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path Self_efb4_efb4_mlp.pt
```

### Stage 2: KD on SALICON (Teacher: EfficientNet-B4 MLP from Stage 1, Student: EEEA-Net-C2 MLP)
```
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --alpha 0.9 --batch_size 64 --no_epochs 25 --seed 3408 --model_val_path mesal_s3408.pt
python eval_full.py --model eeeac2_mlp --ckpt mesal_s3408.pt --key student --dataset salicon --out_dir eval/mesal_s3408
```
`vKD.py` loads the key `student` of the Stage 1 checkpoint as the teacher and saves both networks; the ME-Sal checkpoint holds the student under the key `student` and the Stage 2 teacher under the key `teacher`.

### Gradient accumulation in `main.py` and `onestage.py`
With the default `--accum_fix 0`, the training loop zeroes the gradients at every mini-batch and updates the model on every `--batch_size_mul`-th mini-batch, so each update uses one mini-batch and only one in `--batch_size_mul` mini-batches per epoch is used. The paper calls this the sparse-update schedule. With `--accum_fix 1`, the gradients of `--batch_size_mul` mini-batches are summed before each update (standard gradient accumulation), so every mini-batch is used. Stage 1 uses 16-image mini-batches and four accumulation steps. The Stage 2 teacher of ME-Sal and the three-seed Stage 1 study use the sparse-update schedule. The runs of Tables I and II use every mini-batch with 64 images per update. With standard gradient accumulation, the Stage 1 gain replicates, but its transfer to the Stage 2 student is weaker and not significant after the Holm correction, so the paper shows this transfer only for teachers of the sparse-update schedule.

## Reproducing the TMM paper

The commands below are those of the paper runs, written relative to the repository root. `<...>` marks a path to fill in: `<stage1_ckpt>` is a Stage 1 checkpoint, `<ckpt>` a trained checkpoint, and `<out>` an output directory. Arguments not listed keep their defaults (`--dataset salicon`, `--dataset_dir data/`, `--learning_rate 0.0001`). `S` is a seed. Every training run is evaluated on the full SALICON validation split (5,000 images, per image) with
```
python eval_full.py --model <model> --ckpt <ckpt> --key student --dataset salicon --out_dir <out>
```
(`--key student1` for the compact student of `onestage.py`; `--model efb4 --key teacher` for the CNN teacher of a Self-PKD run). Statistics (Welch's t-test, Holm correction, TOST) are computed from these per-run summaries.

### Table I: CNN and MLP decoders on five backbones
One run per model, seed 3408, 64 images per update:
```
# GhostNet, MobileNetV3 (MLP), OFA595, EEEA-Net-C2
python main.py --mode nokd --student <model> --batch_size 64 --seed 3408 --no_epochs 25 --model_val_path <ckpt>
# MobileNetV3 with the CNN decoder
python main.py --mode nokd --student mbv3 --batch_size 64 --learning_rate 1e-5 --seed 3408 --no_epochs 25 --model_val_path <ckpt>
# EfficientNet-B4 (efb4, efb4_mlp)
python main.py --mode nokd --student <model> --batch_size 32 --batch_size_mul 2 --accum_fix 1 --seed 3408 --no_epochs 25 --model_val_path <ckpt>
```
`<model>` is `ghostnet`, `ghostnet_mlp`, `mbv3_mlp`, `ofa595`, `ofa595_mlp`, `eeeac2`, or `eeeac2_mlp`. The three-seed EEEA-Net-C2 comparison repeats the EEEA-Net-C2 commands with seeds 3408, 3409, and 3410.

Latency and energy (384 × 384, batch 1; one process per model):
```
# RTX 3090 GPU: 50 warm-up passes, 5 trials of 500 synchronized passes, GMac with ptflops
python bench_latency.py --models <model> --size 384 384 --device cuda --idle_s 10 --pause_s 2 --warmup 50 --iters 500 --trials 5 --macs 1 --out_json <out>.json
# Ryzen 5 2600 CPU, 6 threads: 10 warm-up passes, 5 trials of 100 passes (20 for models slower than 1 s)
CUDA_VISIBLE_DEVICES= python bench_latency.py --models <model> --size 384 384 --device cpu --idle_s 10 --pause_s 2 --threads 6 --warmup 10 --iters 100 --trials 5 --slow_ms 1000 --slow_iters 20 --macs 0 --out_json <out>.json
```
CPU energy is read from the RAPL package counter, which needs read permission on `/sys/class/powercap/intel-rapl:0/energy_uj`.

### Section IV-C: decoder controls (EEEA-Net-C2, no distillation)
Training, for `<model>` in `eeeac2_mlp`, `eeeac2_cnn3`, `eeeac2` (seeds 3408-3413, six per decoder) and `eeeac2_cnn3lr`, `eeeac2_mlpdw`, `eeeac2_cnn3dw` (seeds 3408-3410):
```
python main.py --mode nokd --student <model> --batch_size 64 --seed S --no_epochs 25 --model_val_path <ckpt>
```
CPU latency over five sessions; each session times all six models in a random order (Python `random.Random(seed).shuffle`, session seeds 1101-1105), one process per model:
```
CUDA_VISIBLE_DEVICES= python bench_latency.py --models <model> --size 384 384 --device cpu --idle_s 10 --pause_s 2 --threads 6 --warmup 10 --iters 100 --trials 5 --slow_ms 1000 --slow_iters 20 --macs 0 --out_json <out>.json
```
Encoder-only and decoder-only latency, and the profiler table:
```
CUDA_VISIBLE_DEVICES= python r11_decomp.py --model <model> --mode time --threads 6 --out_json <out>.json
CUDA_VISIBLE_DEVICES= python r11_decomp.py --model <model> --mode profile --threads 6 --out_txt <out>.txt
```

### Section IV-D: Stage 1 study (Self-PKD student vs. the same network trained alone)
Sparse-update schedule (seeds 3407-3409):
```
python main.py --teacher efb4 --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --seed S --model_val_path <stage1_ckpt>
python main.py --mode nokd --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --seed S --model_val_path <stage1_ckpt>
```
Standard gradient accumulation (seeds 3407-3412): the same two commands with `--accum_fix 1`.
Time-matched control (trained alone for 50 epochs, sparse-update schedule, seeds 3407-3409): the second command with `--no_epochs 50`.
The Stage 1 networks are evaluated with `eval_full.py --model efb4_mlp --key student` (and `--model efb4 --key teacher` for the jointly trained CNN teacher).
The four decoder combinations of Stage 1 (single runs) are in [Self_PKD_Table2.sh](script/Self_PKD_Table2.sh).

### Table II (top): controlled comparison (seeds 3408-3410)
```
# No distillation
python main.py --mode nokd --student eeeac2_mlp --batch_size 64 --seed S --no_epochs 25 --model_val_path <ckpt>
# KD (teacher: EfficientNet-B4 + MLP trained alone on SALICON) and ME-Sal (teacher: the Self-PKD Stage 1 student)
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path <teacher_ckpt> --alpha 0.9 --batch_size 64 --seed S --no_epochs 25 --model_val_path <ckpt>
# PKD (EfficientNet-B4 + MLP teacher trained jointly from ImageNet weights)
python main.py --mode kd --teacher efb4_mlp --student eeeac2_mlp --batch_size 32 --batch_size_mul 2 --accum_fix 1 --seed S --no_epochs 25 --model_val_path <ckpt>
# Single-stage distillation (evaluate with --key student1)
python onestage.py --teacher efb4 --student efb4_mlp --student1 eeeac2_mlp --batch_size 16 --batch_size_mul 4 --accum_fix 1 --alpha1 0.5 --seed S --no_epochs 25 --model_val_path <ckpt>
```
KD and ME-Sal use the same Stage 2 command and differ only in `<teacher_ckpt>`. For ME-Sal, `<teacher_ckpt>` is the Stage 1 checkpoint of the command in [Stage 1](#stage-1-self-pkd-on-salicon-teacher-efficientnet-b4-cnn-student-efficientnet-b4-mlp) (sparse-update schedule). For KD, it is an EfficientNet-B4 + MLP network trained alone (`main.py --mode nokd --student efb4_mlp`); the paper uses an earlier checkpoint of this network. `onestage.py --alpha1 0.5` (the default) reproduces the single-stage row of Table II; `--alpha1 0.9` is the weight-matched single-stage run (seeds 3408-3410), which uses the Stage 2 soft-loss weight.

Protocol-matched KD: the ME-Sal Stage 2 command with `<teacher_ckpt>` = the seed-3407 network trained alone with the Stage 1 protocol (sparse-update schedule; Section IV-D, second command).

Second Self-PKD Stage 2 teacher: the ME-Sal Stage 2 command with the MLP-decoder student of an MLP-MLP Stage 1 run (`main.py --teacher efb4_mlp --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4`).

### Table II (bottom): Stage 2 teacher as the experimental unit
Each Stage 1 network of the Section IV-D study trains one Stage 2 student with the ME-Sal command (seed 3408):
```
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path <stage1_ckpt> --alpha 0.9 --batch_size 64 --seed 3408 --no_epochs 25 --model_val_path <ckpt>
```
- Sparse-update schedule: Self-PKD teachers of seeds 3407-3409; teachers trained alone of seeds 3408 and 3409, plus the seed-3407 teacher, which is the protocol-matched KD teacher and is represented by the mean of its three students (seeds 3408-3410).
- Robustness check: a second student per teacher with `--seed 3409` (five teachers; the protocol-matched KD teacher already has three students).
- Standard gradient accumulation: Self-PKD teachers and teachers trained alone of seeds 3407-3412 (`--accum_fix 1` in Stage 1), one student each.

Each student is evaluated on SALICON with `eval_full.py` and on the five zero-shot datasets with `eval_xdata.py` and `calib_xdata.py` (see Table V).

### Table III and Section IV-F: ME-Sal-U
See [ME-Sal-U](#me-sal-u-unlabeled-images).

### Table IV: SALICON benchmark and latency
The test-set maps are written at 480 × 640, scaled by their maximum, and stored with 12-bit levels and a floor of one level (`requant_test.py`):
```
python gen_test.py --model eeeac2_mlp --ckpt <ckpt> --key student --bits 16 --out_dir <out16>
python requant_test.py --src <out16>/maps --bits 12 --out_dir <out12>
```
`<out12>/submission.zip` is uploaded to the SALICON challenge server. ME-Sal-U uses the same two commands with its checkpoint. With `--bits 8`, `gen_test.py` writes 8-bit maps. ME-Sal latency uses the `bench_latency.py` commands of Table I with `--models eeeac2_mlp`. The other models are timed with their official inference code at their native input sizes through the `--zoo` option of `bench_latency.py`; this code is not part of the repository.

### Table V: zero-shot transfer with calibration
For each dataset `<ds>` in `mit1003`, `cat2000`, `osie`, `pascals`, `dutomron`, and each no-distillation and ME-Sal student of Table II (seeds 3408-3410):
```
python eval_xdata.py --model eeeac2_mlp --ckpt <ckpt> --key student --dataset <ds> --cache_dir cache --out_dir <out>/<ds>
python calib_xdata.py --model eeeac2_mlp --ckpt <ckpt> --key student --dataset <ds> --cache_dir cache --out_dir <out>/calib/<ds>
```
The KD, PKD, and single-stage students use the same commands (`--key student1` for single-stage).

### Table VI: saliency-guided cropping
The window keeps the aspect ratio of the image and covers 25% or 49% of its area (side scale 0.5 or 0.7). For each dataset `<ds>`:
```
python crop_eval.py --arm center --dataset <ds> --dataset_dir data/ --device cpu --no_workers 0 --check 3 --out_dir <out>/center/<ds>
python crop_eval.py --arm oracle --dataset <ds> --dataset_dir data/ --device cpu --check 3 --out_dir <out>/oracle/<ds>
python crop_eval.py --arm model --model eeeac2_mlp --ckpt <ckpt> --dataset <ds> --dataset_dir data/ --check 3 --out_dir <out>/<run>/<ds>
python crop_eval.py --arm model --model efb4_mlp --ckpt <mesal_ckpt> --key teacher --dataset <ds> --dataset_dir data/ --check 3 --out_dir <out>/teacher/<ds>
```
The model arm runs for the no-distillation students with the MLP (`eeeac2_mlp`) and CNN (`--model eeeac2`) decoders and for the KD, PKD, and ME-Sal students of Table II, seeds 3408-3410. The Stage 2 teacher is read from the ME-Sal checkpoint (key `teacher`). The CPU time of the window search is measured with `--arm oracle --device cpu --no_workers 0`.

### Section IV-K: ablation
- Stage 2 W<sub>ts</sub>: the ME-Sal Stage 2 command with `--alpha 0.5`, `0.7`, or `0.8`, seeds 3408-3410 (0.9 is the ME-Sal row of Table II).
- Stage 1 W<sub>ts</sub> from 0.1 to 0.9 (single runs): `main-w.py --alpha <W_ts>`, see [WeightTune_S1.sh](script/WeightTune_S1.sh).

## ME-Sal-U: unlabeled images

ME-Sal-U is ME-Sal Stage 2 (`vKD-w-semi.py`, W<sub>ts</sub> = 0.9, 64 images per update, 25 epochs) with 123,403 unlabeled MS-COCO images (unlabeled2017, no image ID shared with SALICON). After the labeled phase of each epoch, an unlabeled phase trains the student on the teacher maps. The teacher of both phases is the fixed mean of four Self-PKD Stage 2 teachers (T0-T3). Training uses AdamW (default weight decay), bfloat16 autocast, float32 losses, gradient clipping at a norm of 1.0, and unlabeled inputs of 384 × 384. The deployed network is that of ME-Sal (`eeeac2_mlp`, 384 × 384, float32 inference).

Teachers (EfficientNet-B4 + MLP decoder, key `student` of each Stage 1 checkpoint):
- T0: the Stage 2 teacher of ME-Sal, the Self-PKD student of the 2025 Stage 1 run (seed 3407, two RTX 3060 GPUs; the command of [Stage 1](#stage-1-self-pkd-on-salicon-teacher-efficientnet-b4-cnn-student-efficientnet-b4-mlp)).
- T1-T3: the Self-PKD students of the three-seed Stage 1 study with the sparse-update schedule (seeds 3407-3409, RTX 3090):
```
python main.py --teacher efb4 --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --seed S --model_val_path <stage1_ckpt>
```

Training (seeds 3414, 3415, 3416), with `T0,T1,T2,T3` the four checkpoint paths:
```
# ME-Sal-U
python vKD-w-semi.py --teacher efb4_mlp --student eeeac2_mlp --alpha 0.9 --batch_size 64 --model_salicon_path T0 --unlabel mscoco-u --unlabel_path <mscoco_dir> --fix_seed 1 --dataset_dir <data> --fp32_loss 1 --grad_clip 1.0 --amp bf16 --teacher_ckpts T0,T1,T2,T3 --unl_hw 384 384 --no_epochs 25 --seed S --model_val_path <ckpt>
# Control: teacher T0 alone, unlabeled images at 288 x 384
python vKD-w-semi.py --teacher efb4_mlp --student eeeac2_mlp --alpha 0.9 --batch_size 64 --model_salicon_path T0 --unlabel mscoco-u --unlabel_path <mscoco_dir> --fix_seed 1 --dataset_dir <data> --fp32_loss 1 --grad_clip 1.0 --amp bf16 --no_epochs 25 --seed S --model_val_path <ckpt>
```
`--fix_seed 1` is required for `--seed` to take effect in `vKD-w-semi.py`. GPU training is not bit-deterministic, so a rerun with the same seed differs slightly. One ME-Sal-U run takes about 10.4 h on one RTX 3090 GPU (about 4.3 h for the control). With the default `--amp fp16`, the student output can underflow to zero and the KLD gradient explodes; 7 of 13 fp16 runs with unlabeled images diverged or showed a lasting loss jump, against none of 6 with `--amp bf16`.

Evaluation on the full SALICON validation split:
```
python eval_ens.py --model eeeac2_mlp --ckpt <ckpt> --key student --dataset salicon --dataset_dir <data> --out_dir <out>
```
SALICON test maps (12-bit levels, floor of one level):
```
python gen_test.py --model eeeac2_mlp --ckpt <ckpt> --key student --bits 16 --out_dir <out16>
python requant_test.py --src <out16>/maps --bits 12 --out_dir <out12>
```
The test-server submission is the run with the median validation CC (seed 3415). Checkpoints are not included in this repository.

SALICON validation (Table III), mean ± standard deviation over seeds 3414-3416, per image with `eval_ens.py`; Semi-PKD is its published checkpoint evaluated with the same code:

| **Metric** | **Control**     | **ME-Sal-U**    | **Semi-PKD** |
|:-----------|:---------------:|:---------------:|:------------:|
| CC↑        | 0.9122 ± 0.0001 | 0.9151 ± 0.0001 | 0.9142       |
| KLD↓       | 0.1822 ± 0.0003 | 0.1760 ± 0.0002 | 0.1767       |
| NSS↑       | 1.9533 ± 0.0001 | 1.9567 ± 0.0008 | 1.9826       |
| SIM↑       | 0.8041 ± 0.0001 | 0.8070 ± 0.0002 | 0.8054       |
| AUC↑       | 0.8723 ± 0.0000 | 0.8729 ± 0.0000 | 0.8735       |

ME-Sal-U is better than the control on all five metrics (Holm-adjusted p ≤ 0.017). Against Semi-PKD, its CC and SIM are higher and its KLD is lower, but its NSS and AUC are lower.

## Results

### Controlled comparison on SALICON validation (EfficientNet-B4 teacher, EEEA-Net-C2 student with an MLP decoder)

Top: mean ± standard deviation over three training runs (seeds 3408-3410), evaluated per image on all 5,000 validation images with `eval_full.py`. Time is the student training time per run on one RTX 3090 GPU; it excludes the fixed teachers of KD and ME-Sal (one Stage 1 run of about 133 min for ME-Sal). Bottom: three Stage 2 teachers per row (Stage 1 teachers of the sparse-update schedule), one Stage 2 student per teacher.

| **Method**                       | **CC**↑             | **KLD**↓            | **NSS**↑            | **SIM**↑            | **AUC**↑            | **Time (min)** |
|:---------------------------------|:-------------------:|:-------------------:|:-------------------:|:-------------------:|:-------------------:|:--------------:|
| No distillation                  | 0.8980 ± 0.0011     | 0.2060 ± 0.0012     | 1.9164 ± 0.0050     | 0.7894 ± 0.0011     | 0.8697 ± 0.0002     | 37             |
| KD                               | 0.8980 ± 0.0007     | 0.2124 ± 0.0026     | 1.9226 ± 0.0035     | 0.7908 ± 0.0009     | 0.8692 ± 0.0001     | 51             |
| KD (protocol-matched teacher)    | 0.9025 ± 0.0008     | 0.2040 ± 0.0025     | 1.9273 ± 0.0037     | 0.7963 ± 0.0007     | 0.8702 ± 0.0002     | 51             |
| PKD                              | 0.9040 ± 0.0013     | 0.1993 ± 0.0010     | 1.9298 ± 0.0032     | 0.7970 ± 0.0018     | 0.8707 ± 0.0003     | 79             |
| Single-stage distillation        | 0.9019 ± 0.0003     | 0.2010 ± 0.0026     | 1.9349 ± 0.0030     | 0.7949 ± 0.0006     | 0.8704 ± 0.0002     | 184            |
| **ME-Sal**                      | **0.9077 ± 0.0003** | **0.1898 ± 0.0002** | **1.9394 ± 0.0016** | **0.8003 ± 0.0004** | **0.8714 ± 0.0001** | 52             |
| *Teacher as the unit*            |                     |                     |                     |                     |                     |                |
| Teachers trained alone           | 0.9031 ± 0.0005     | 0.2021 ± 0.0023     | 1.9292 ± 0.0017     | 0.7968 ± 0.0004     | 0.8704 ± 0.0001     | -              |
| Self-PKD Stage 2 teachers        | 0.9081 ± 0.0002     | 0.1882 ± 0.0011     | 1.9410 ± 0.0011     | 0.8005 ± 0.0001     | 0.8715 ± 0.0000     | -              |

With standard gradient accumulation in Stage 1, the students of six Self-PKD teachers reach a CC of 0.9029 ± 0.0007, against 0.8994 ± 0.0031 for six teachers trained alone, and no metric differs significantly after the Holm correction.

### SALICON benchmark (official test server)

Latency: batch size 1, mean ± standard deviation, at the native input size of each model. ME-Sal and ME-Sal-U are the same network at inference (one latency); their maps use 12-bit levels with a floor of one level. See the paper for all compared models; SalNAS-XL and Semi-PKD are better than ME-Sal on six of the seven metrics, all except SIM. ME-Sal-U has a CC of 0.914 against 0.913 for Semi-PKD and a KLD of 0.192 against 0.191, within the rounding of three decimals, and a lower NSS (1.992 against 2.021) and sAUC (0.747 against 0.748).

| **Model**         | **sAUC**↑ | **IG**↑ | **NSS**↑ | **CC**↑ | **AUC**↑ | **SIM**↑ | **KLD**↓ | **Input (H × W)** | **RTX 3090 GPU (ms)** | **Ryzen 5 2600 CPU (ms)** |
|:------------------|:---------:|:-------:|:--------:|:-------:|:--------:|:--------:|:--------:|:-----------------:|:---------------------:|:-------------------------:|
| SimpleNet         | 0.743     | 0.880   | 1.960    | 0.907   | 0.869    | 0.793    | 0.201    | 256 × 256         | 29.3 ± 0.8            | 467.8 ± 9.8               |
| PKD               | 0.744     | 0.887   | 1.967    | 0.905   | 0.868    | 0.793    | 0.201    | 384 × 384         | 10.8 ± 0.6            | 83.9 ± 5.7                |
| Semi-PKD          | 0.748     | 0.913   | 2.021    | 0.913   | 0.870    | 0.799    | 0.191    | 288 × 384         | 10.1 ± 0.5            | 44.5 ± 2.7                |
| FastSal (variant C) | 0.732   | 0.770   | 1.845    | 0.874   | 0.863    | 0.768    | 0.288    | 192 × 256         | 6.0 ± 0.2             | 110.5 ± 5.3               |
| **ME-Sal**        | 0.745     | 0.902   | 1.978    | 0.906   | 0.868    | 0.801    | 0.208    | 384 × 384         | 9.7 ± 0.4             | **41.3 ± 3.2**            |
| **ME-Sal-U**      | 0.747     | 0.923   | 1.992    | 0.914   | 0.870    | 0.809    | 0.192    | 384 × 384         | 9.7 ± 0.4             | **41.3 ± 3.2**            |

## Citation

If you use ME-Sal or any part of this research, please cite the PKD paper on which it builds:
```
@ARTICLE{umer2022device,
  author={Umer, Ayaz and Termritthikun, Chakkrit and Qiu, Tie and Leong, Philip H. W. and Lee, Ivan},
  journal={IEEE Transactions on Industrial Informatics}, 
  title="{On-Device Saliency Prediction Based on Pseudoknowledge Distillation}", 
  year={2022},
  volume={18},
  number={9},
  pages={6317-6325},
  doi={10.1109/TII.2022.3153365}}
```

## License 

Apache-2.0 License
