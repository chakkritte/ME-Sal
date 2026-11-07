# ME-Sal: Multi-Layer Perceptron Decoder Distillation for Fast and Efficient Saliency Prediction

This is the official implementation of **ME-Sal (MLP-decoder Efficient Saliency prediction)**, a fast and efficient saliency prediction model that combines a multi-layer perceptron (MLP) decoder with two-stage distillation, by [Chakkrit Termritthikun](https://chakkritte.github.io/cv/) and co-authors.

<p align="center">
  <img src="img/ME-Sal.png" alt="ME-Sal">
</p>

**This code is based on the implementation of [PKD](https://github.com/chakkritte/PKD), [EML-NET-Saliency](https://github.com/SenJia/EML-NET-Saliency), [SimpleNet](https://github.com/samyak0210/saliency), [MSI-Net](https://github.com/alexanderkroner/saliency), and [EEEA-Net](https://github.com/chakkritte/EEEA-Net).**

## Overview

- **MLP decoder.** An all-MLP decoder adapted from SegFormer replaces the CNN decoder of the FCN encoder-decoder framework. It projects three encoder scales (1/8, 1/16, 1/32) with per-pixel linear layers, upsamples them to 1/8, and fuses and predicts with point-wise (1×1) layers; a fixed Gaussian blur smooths the output at inference. With the EEEA-Net-C2 backbone, compared with the CNN decoder, it reduces computation by 1.70×, parameters by 1.24×, CPU latency by 2.03×, and CPU energy per image by 1.99×, with no significant CC difference over three training runs.
- **Stage 1: Self-PKD.** The teacher and student are trained jointly; they share the same backbone but use different decoders (CNN or MLP), giving four combinations per backbone. The EfficientNet-B4 student with an MLP decoder (teacher: EfficientNet-B4 with a CNN decoder) becomes more accurate than its own teacher.
- **Stage 2: KD.** This Stage 1 student is used as a fixed teacher for a compact student with an MLP decoder (e.g., EEEA-Net-C2). The final EEEA-Net-C2 student is ME-Sal (3.68 M parameters, 1.05 GMac).
- **Evaluation.** SALICON (validation split and official test server) and zero-shot transfer to MIT1003, CAT2000, OSIE, PASCAL-S, and DUT-OMRON, with CC, KLD, NSS, SIM, AUC, and shuffled AUC.

## Environment

The original experiments (Stage 1, the single-run Stage 2 table, and the W<sub>ts</sub> sweeps) used:
 - Ubuntu 20.04.4 LTS, Python 3.6.13, CUDA 11.6, PyTorch 1.10.2, TorchVision 0.11.3
 - two NVIDIA GeForce RTX 3060 GPUs

The decoder comparison, the three-seed controlled comparison, the evaluation, and all latency and energy measurements used:
 - Python 3.11.11, CUDA 11.8, PyTorch 2.0.1, TorchVision 0.15.2
 - one NVIDIA GeForce RTX 3090 GPU and an AMD Ryzen 5 2600 CPU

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

## Scripts

| **Script**        | **Purpose**                                                    | **Commands**                                                                 |
|:------------------|:---------------------------------------------------------------|:-----------------------------------------------------------------------------|
| `main.py`         | No distillation, Stage 1 (Self-PKD), and PKD                   | [NoKD_Table1.sh](script/NoKD_Table1.sh), [Self_PKD_Table2.sh](script/Self_PKD_Table2.sh), [PKD-stage2_Table3.sh](script/PKD-stage2_Table3.sh) |
| `vKD.py`          | Stage 2 KD (two-stage distillation, ME-Sal)                    | [KD-stage2_Table3.sh](script/KD-stage2_Table3.sh)                            |
| `KD.py`           | KD baseline (teacher without Stage 1 pretraining)              | [KD-Table3-2model.sh](script/KD-Table3-2model.sh)                            |
| `onestage.py`     | Single-stage distillation, all three models trained in one loop | [1stage.sh](script/1stage.sh)                                                |
| `main-w.py`       | W<sub>ts</sub> ablation in Stage 1                             | [WeightTune_S1.sh](script/WeightTune_S1.sh)                                  |
| `vKD-w.py`        | W<sub>ts</sub> ablation in Stage 2                             | [WeightTune.sh](script/WeightTune.sh)                                        |
| `vKD-w-semi.py`   | Stage 2 with additional unlabeled data (MS-COCO, ImageNet, Food-101) | [Semi.sh](script/Semi.sh)                                              |
| `bench_latency.py`| Latency and CPU/GPU energy per image (mean ± std over trials)  | -                                                                            |
| `eval_full.py`    | Per-image evaluation on the full SALICON validation split      | -                                                                            |
| `eval_xdata.py`   | Zero-shot evaluation on MIT1003, CAT2000, OSIE, PASCAL-S, DUT-OMRON (incl. sAUC) | -                                                  |
| `gen_test.py`     | SALICON test-set maps and submission zip                        | -                                                                            |

## Usage

All training commands for each table are in the [script](script/) folder. The Adam optimizer is used with a cosine annealing learning-rate scheduler. `--learning_rate` (default 0.0001) is the rate of a teacher trained together with its student; every student uses 10 times this rate (0.001). Each run lasts 25 epochs on SALICON. `vKD.py` weights the teacher loss with `--alpha` (W<sub>ts</sub>, default 0.9); the single-run Stage 2 table of the paper used 0.8 and the three-seed controlled comparison 0.9.

### No distillation (CNN vs. MLP decoder)
```
python main.py --student eeeac2_mlp --no_epochs 25 --mode nokd
python main.py --student eeeac2 --no_epochs 25 --mode nokd
```

### Stage 1: Self-PKD on SALICON (Teacher: EfficientNet-B4 CNN, Student: EfficientNet-B4 MLP)
```
python main.py --teacher efb4 --student efb4_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path Self_efb4_efb4_mlp.pt
```

### Stage 2: KD on SALICON (Teacher: EfficientNet-B4 MLP from Stage 1, Student: EEEA-Net-C2 MLP)
```
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --no_epochs 25 --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path vKD_efb4_mlp_eeeac2_mlp.pt
```

### Controlled comparison (three seeds, 64 images per update)
```
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --alpha 0.9 --batch_size 64 --no_epochs 25 --seed 3408 --model_val_path mesal_s3408.pt
python eval_full.py --model eeeac2_mlp --ckpt mesal_s3408.pt --dataset salicon --out_dir eval/mesal_s3408
```
Seeds 3408, 3409, and 3410 were used. For runs with smaller mini-batches, `--accum_fix 1` accumulates gradients over `--batch_size_mul` mini-batches (the original runs reset the gradients at every mini-batch; see the paper).

## Results

### Controlled comparison on SALICON validation (EfficientNet-B4 teacher, EEEA-Net-C2 student with an MLP decoder)

Mean ± standard deviation over three training runs (seeds 3408-3410), evaluated per image on all 5,000 validation images with `eval_full.py`. Time is the student training time per run on one RTX 3090 GPU.

| **Method**                | **CC**↑             | **KLD**↓            | **NSS**↑            | **SIM**↑            | **AUC**↑            | **Time (min)** |
|:--------------------------|:-------------------:|:-------------------:|:-------------------:|:-------------------:|:-------------------:|:--------------:|
| No distillation           | 0.8980 ± 0.0011     | 0.2060 ± 0.0012     | 1.9164 ± 0.0050     | 0.7894 ± 0.0011     | 0.8697 ± 0.0002     | 37             |
| KD                        | 0.8980 ± 0.0007     | 0.2124 ± 0.0026     | 1.9226 ± 0.0035     | 0.7908 ± 0.0009     | 0.8692 ± 0.0001     | 51             |
| PKD                       | 0.9040 ± 0.0013     | 0.1993 ± 0.0010     | 1.9298 ± 0.0032     | 0.7970 ± 0.0018     | 0.8707 ± 0.0003     | 79             |
| Single-stage distillation | 0.9019 ± 0.0003     | 0.2010 ± 0.0026     | 1.9349 ± 0.0030     | 0.7949 ± 0.0006     | 0.8704 ± 0.0002     | 184            |
| **ME-Sal (ours)**         | **0.9077 ± 0.0003** | **0.1898 ± 0.0002** | **1.9394 ± 0.0016** | **0.8003 ± 0.0004** | **0.8714 ± 0.0001** | 52             |

The ME-Sal teacher needs one Stage 1 run (about 2.2 h on the same GPU), which is reused for every further student.

### SALICON benchmark (official test server)

Latency: batch size 1, mean over trials, at the native input size of each model. See the paper for all compared models; RINet, GSGNet, SalNAS-XL + Self-KD, and Semi-PKD are more accurate on six or all seven accuracy metrics.

| **Model**         | **sAUC**↑ | **IG**↑ | **NSS**↑ | **CC**↑ | **AUC**↑ | **SIM**↑ | **KLD**↓ | **Input (H × W)** | **RTX 3090 GPU (ms)** | **Ryzen 5 2600 CPU (ms)** |
|:------------------|:---------:|:-------:|:--------:|:-------:|:--------:|:--------:|:--------:|:-----------------:|:---------------------:|:-------------------------:|
| SimpleNet         | 0.743     | 0.880   | 1.960    | 0.907   | 0.869    | 0.793    | 0.201    | 256 × 256         | 29.3                  | 467.8                     |
| PKD               | 0.744     | 0.887   | 1.967    | 0.905   | 0.868    | 0.793    | 0.201    | 384 × 384         | 10.8                  | 83.9                      |
| Semi-PKD          | 0.748     | 0.913   | 2.021    | 0.913   | 0.870    | 0.799    | 0.191    | 288 × 384         | 10.1                  | 44.5                      |
| FastSal (variant C) | 0.732   | 0.770   | 1.845    | 0.874   | 0.863    | 0.768    | 0.288    | 192 × 256         | 6.0                   | 110.5                     |
| **ME-Sal (ours)** | 0.745     | 0.902   | 1.978    | 0.906   | 0.868    | 0.801    | 0.208    | 384 × 384         | 9.7                   | **41.3**                  |

## Citation

If you use ME-Sal or any part of this research, please cite our previous work, PKD:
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
