# ME-Sal

Code for **"ME-Sal: Efficient Saliency Prediction with an MLP Decoder and Two-Stage Distillation"** (paper under review).

Convolutional saliency models are slow on the CPUs of multimedia devices. ME-Sal (MLP-decoder Efficient Saliency prediction) pairs a multi-layer perceptron (MLP) decoder with an HGNetV2-B2 encoder and trains it by two-stage distillation from a DINOv3 ConvNeXt-T. In Stage 1, self-pseudoknowledge distillation (Self-PKD) trains a ConvNeXt-T MLP-decoder network under a ConvNeXt-T convolutional-decoder teacher; in Stage 2, this network is a fixed knowledge distillation (KD) teacher. On eleven backbones, a full-resolution convolutional decoder raises the model's CPU latency 1.38 to 2.60 times over the MLP decoder. ME-Sal reaches a SALICON validation correlation coefficient (CC) of 0.9145, above no distillation (0.9059) and KD (0.9071) and, with the sparse-update Stage 1, slightly above pseudoknowledge distillation (PKD) and single-stage distillation. Without fine-tuning on five other eye-tracking datasets, it has a higher raw CC than no distillation, KD, and PKD. In saliency-guided cropping, its window keeps 0.788 of the human fixations at 25% of the image area, against 0.714 for a centered window. Without unlabeled images, it is close to Semi-PKD in validation (0.9142) and test (0.913) CC at 59.7 against 44.5 ms CPU latency (smaller Semi-PKD input); with them, ME-Sal-U reaches a test CC of 0.918.

<p align="center"><img src="assets/workflow.png" width="90%" alt="ME-Sal training"></p>

*Training of ME-Sal. Stage 1 (Self-PKD) jointly trains a CNN teacher (ConvNeXt-T, CNN decoder) and the Self-PKD teacher (ConvNeXt-T, MLP decoder), both from DINOv3 weights. In Stage 2 (KD), the fixed Self-PKD teacher teaches the HGNetV2-B2 student (ME-Sal).*

<p align="center"><img src="assets/mlp_decoder.png" width="90%" alt="MLP decoder"></p>

*MLP decoder with the HGNetV2-B2 encoder. The 1/8, 1/16, and 1/32 features are projected to 128 channels by per-pixel linear layers, upsampled to 1/8, concatenated, and fused and predicted by two point-wise (1 × 1) layers; a fixed Gaussian blur smooths the output at inference.*

## Results

**CNN and MLP decoders on HGNetV2-B2** (SALICON validation, one run per model; latency per image at 384 × 384, batch size 1, RTX 3090 GPU and Ryzen 5 2600 CPU with 6 threads). The MLP model is the ME-Sal network trained without distillation. See the paper for all eleven backbones.

| Decoder | Params (M) | GMac  | GPU latency (ms) | CPU latency (ms) | CC↑    | KLD↓   | NSS↑   | SIM↑   | AUC↑   |
|:--------|-----------:|------:|-----------------:|-----------------:|-------:|-------:|-------:|-------:|-------:|
| CNN     | 22.67      | 10.57 | 9.21             | 155.01           | 0.9073 | 0.1923 | 1.9436 | 0.7984 | 0.8712 |
| MLP     | 6.42       | 3.69  | 7.82             | 59.73            | 0.9062 | 0.1934 | 1.9411 | 0.7972 | 0.8713 |

**Controlled comparison on SALICON validation** (ConvNeXt-T teacher, HGNetV2-B2 student; mean ± standard deviation over three runs, seeds 3408 to 3410). ME-Sal: three students of one teacher. Time: student training per run on one RTX 3090 GPU, without the fixed teachers (one Self-PKD Stage 1 run takes 124 min).

| Method                    | CC↑             | KLD↓            | NSS↑            | SIM↑            | AUC↑            | Time (min) |
|:--------------------------|:---------------:|:---------------:|:---------------:|:---------------:|:---------------:|-----------:|
| No distillation           | 0.9059 ± 0.0003 | 0.1965 ± 0.0014 | 1.9454 ± 0.0020 | 0.7978 ± 0.0003 | 0.8711 ± 0.0001 | 37         |
| KD                        | 0.9071 ± 0.0002 | 0.1986 ± 0.0013 | 1.9429 ± 0.0017 | 0.8004 ± 0.0005 | 0.8709 ± 0.0001 | 53         |
| PKD                       | 0.9120 ± 0.0006 | 0.1844 ± 0.0013 | 1.9563 ± 0.0029 | 0.8044 ± 0.0008 | 0.8724 ± 0.0001 | 78         |
| Single-stage distillation | 0.9130 ± 0.0001 | 0.1820 ± 0.0011 | 1.9570 ± 0.0005 | 0.8053 ± 0.0008 | 0.8726 ± 0.0000 | 178        |
| **ME-Sal**                | **0.9145 ± 0.0001** | **0.1784 ± 0.0001** | **1.9574 ± 0.0003** | **0.8067 ± 0.0001** | **0.8728 ± 0.0000** | 53 |

**SALICON test set** (official server; latency at the native input size of each model, batch size 1, mean ± standard deviation). ME-Sal-U is the same network as ME-Sal trained with unlabeled images, so it has the same latency. † Trained with additional (unlabeled) images. See the paper for all compared models.

| Model      | Params (M) | sAUC↑ | IG↑   | NSS↑  | CC↑   | AUC↑  | SIM↑  | KLD↓  | Input (H × W) | GPU (ms)   | CPU (ms)   |
|:-----------|-----------:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-------------:|:----------:|:----------:|
| Semi-PKD † | 4.5        | 0.748 | 0.913 | 2.021 | 0.913 | 0.870 | 0.799 | 0.191 | 288 × 384     | 10.1 ± 0.5 | 44.5 ± 2.7 |
| ME-Sal     | 6.4        | 0.746 | 0.918 | 1.991 | 0.913 | 0.869 | 0.808 | 0.196 | 384 × 384     | 7.8 ± 0.1  | 59.7 ± 2.4 |
| ME-Sal-U † | 6.4        | 0.748 | 0.933 | 1.998 | 0.918 | 0.871 | 0.813 | 0.184 | 384 × 384     | 7.8 ± 0.1  | 59.7 ± 2.4 |

<p align="center"><img src="assets/latency_cc.png" width="60%" alt="CC against CPU latency"></p>

*CC on the SALICON test set against CPU latency (Ryzen 5 2600, batch 1, native input size of each model). † Trained with additional images.*

## Installation

The paper runs used Python 3.11.11, CUDA 11.8, PyTorch 2.0.1, TorchVision 0.15.2, timm 1.0.31, and NumPy 1.26.4:

```
git clone https://github.com/chakkritte/ME-Sal/
cd ME-Sal
conda create -n mesal python=3.11
conda activate mesal
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-pt2.txt --no-cache-dir
pip install timm==1.0.31
```

The HGNetV2-B2 (`hgnetv2_b2.ssld_stage2_ft_in1k`) and DINOv3 ConvNeXt-T (`convnext_tiny.dinov3_lvd1689m`) weights are downloaded by timm from the Hugging Face Hub on first use. These pretrained weights are subject to their own licenses.

### Models

Models are named by registry keys (`models/registry.py`, `TIMM_AUTO` in `models/backbone.py`): `ta_<key>` has the CNN decoder and `ta_<key>_mlp` the MLP decoder.

| Key               | Network                                              |
|:------------------|:-----------------------------------------------------|
| `ta_hgv2b2_mlp`   | HGNetV2-B2 with the MLP decoder (ME-Sal, ME-Sal-U)   |
| `ta_hgv2b2`       | HGNetV2-B2 with the CNN decoder                      |
| `ta_cnxt_dv3_mlp` | DINOv3 ConvNeXt-T with the MLP decoder (Stage 2 teacher) |
| `ta_cnxt_dv3`     | DINOv3 ConvNeXt-T with the CNN decoder (Stage 1 CNN teacher) |

### Data

`DATA_DIR` holds the datasets (the path passed to `--dataset_dir` must end with `/`). SALICON is used for training and validation; MIT1003, CAT2000, OSIE, PASCAL-S, and DUT-OMRON only for zero-shot evaluation. ME-Sal-U also uses the MS-COCO `unlabeled2017` images in `COCO_DIR`.

```
DATA_DIR/
  salicon/    stimuli/{train,val,test}/*.jpg   saliency/{train,val}/*.png   fixations/{train,val}/*.mat
  mit1003/    stimuli/*.jpeg   saliency/*_fixMap.jpg   fixations/*_fixPts.jpg
  cat2000/    stimuli/<category>/*.jpg   saliency/<category>/*.jpg   fixations/<category>/*.mat
  osie/  pascals/  dutomron/    stimuli/*.jpg   saliency/*.png   fixations/*.png
COCO_DIR/
  unlabeled2017/*.jpg
```

## Pretrained checkpoints

The ME-Sal, ME-Sal-U, and Stage 2 teacher checkpoints will be released. Every checkpoint stores the network under the key `student` (`student1` for single-stage distillation).

## Training

All runs use Adam (AdamW for ME-Sal-U), a cosine schedule, 25 epochs, and bfloat16 autocast (`--amp bf16`). `--learning_rate` is the teacher rate; the student is trained at 10 times this rate, so `--learning_rate 1e-5` gives 0.00001 for a jointly trained teacher and 0.0001 for every student.

### Stage 1: Self-PKD

ConvNeXt-T CNN-decoder teacher and ConvNeXt-T MLP-decoder student, both from DINOv3 weights, with 16-image mini-batches and four accumulation steps (124 min on one RTX 3090 GPU):

```
python main.py --teacher ta_cnxt_dv3 --student ta_cnxt_dv3_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --accum_fix 0 \
    --amp bf16 --learning_rate 1e-5 --seed 3407 --dataset salicon --dataset_dir DATA_DIR/ --model_val_path ckpts/stage1_s3407.pt
```

With `--accum_fix 0`, the script zeroes the gradients at every mini-batch and updates on every fourth one, so only a quarter of the mini-batches is used (the sparse-update schedule of the paper). `--accum_fix 1` gives standard gradient accumulation. The MLP-decoder network (key `student`) is the Stage 2 teacher.

### Stage 2: ME-Sal

The Stage 2 teacher is fixed; W<sub>ts</sub> = 0.9 (`--alpha`). One run takes 53 min:

```
python vKD.py --teacher ta_cnxt_dv3_mlp --student ta_hgv2b2_mlp --model_salicon_path ckpts/stage1_s3407.pt --alpha 0.9 --batch_size 64 \
    --amp bf16 --learning_rate 1e-5 --seed 3408 --no_epochs 25 --dataset salicon --dataset_dir DATA_DIR/ --model_val_path ckpts/mesal_s3408.pt
```

The controlled comparison uses seeds 3408, 3409, and 3410.

### Controlled comparison: other methods

Each command takes the common options `--amp bf16 --learning_rate 1e-5 --seed S --no_epochs 25 --dataset salicon --dataset_dir DATA_DIR/ --model_val_path <ckpt>`:

```
# No distillation
python main.py --mode nokd --student ta_hgv2b2_mlp --batch_size 64 --batch_size_mul 1 --accum_fix 1 ...
# KD (teacher: ConvNeXt-T MLP decoder trained on the ground truth, as the no-distillation command with --student ta_cnxt_dv3_mlp and seed 3407)
python vKD.py --teacher ta_cnxt_dv3_mlp --student ta_hgv2b2_mlp --model_salicon_path <kd_teacher_ckpt> --alpha 0.9 --batch_size 64 ...
# PKD
python main.py --mode kd --teacher ta_cnxt_dv3_mlp --student ta_hgv2b2_mlp --batch_size 32 --batch_size_mul 2 --accum_fix 1 ...
# Single-stage distillation (checkpoint key student1)
python onestage.py --teacher ta_cnxt_dv3 --student ta_cnxt_dv3_mlp --student1 ta_hgv2b2_mlp --batch_size 16 --batch_size_mul 4 --accum_fix 1 --alpha1 0.9 ...
```

### ME-Sal-U

Stage 2 with the 123,403 MS-COCO `unlabeled2017` images, disjoint from SALICON. The teacher map is the mean map of three Self-PKD Stage 1 networks (the Stage 1 command with seeds 3407, 3417, and 3427). The unlabeled images are resized to 384 × 384; training uses AdamW, float32 losses, and gradient-norm clipping at 1.0 (8.1 h on one RTX 3090 GPU):

```
python vKD-w-semi.py --teacher ta_cnxt_dv3_mlp --student ta_hgv2b2_mlp --alpha 0.9 --batch_size 64 --model_salicon_path ckpts/stage1_s3407.pt \
    --teacher_ckpts ckpts/stage1_s3407.pt,ckpts/stage1_s3417.pt,ckpts/stage1_s3427.pt --unlabel mscoco-u --unlabel_path COCO_DIR \
    --unl_hw 384 384 --fix_seed 1 --fp32_loss 1 --grad_clip 1.0 --amp bf16 --learning_rate 1e-5 --dataset salicon --dataset_dir DATA_DIR/ \
    --seed 3408 --no_epochs 25 --model_val_path ckpts/mesalu_s3408.pt
```

`--fix_seed 1` is required for `--seed` to take effect in `vKD-w-semi.py`. GPU training is not bit-deterministic, so a rerun with the same seed differs slightly.

## Evaluation

**SALICON validation.** Every metric (CC, KLD, NSS, SIM, AUC-Judd) is computed per image and averaged over all 5,000 validation images; the result is written to `<out_dir>/summary.json` and `<out_dir>/per_image.csv`:

```
python eval_full.py --model ta_hgv2b2_mlp --ckpt ckpts/mesal_s3408.pt --key student --dataset salicon --dataset_dir DATA_DIR/ \
    --device cuda --limit 0 --out_dir results/mesal_s3408/salicon
```

**Zero-shot transfer** (no fine-tuning; `DATASET` in `mit1003`, `cat2000`, `osie`, `pascals`, `dutomron`). `eval_xdata.py` gives the raw metrics at the native ground-truth resolution and `calib_xdata.py` the calibrated metrics (two-fold cross-fitted blur, exponent, and center-bias weight):

```
python eval_xdata.py --model ta_hgv2b2_mlp --ckpt ckpts/mesal_s3408.pt --key student --dataset DATASET --dataset_dir DATA_DIR/ \
    --device cuda --limit 0 --cache_dir cache --out_dir results/mesal_s3408/DATASET
python calib_xdata.py --model ta_hgv2b2_mlp --ckpt ckpts/mesal_s3408.pt --key student --dataset DATASET --dataset_dir DATA_DIR/ \
    --device cuda --limit 0 --cache_dir cache --out_dir results/calib/mesal_s3408/DATASET
```

**Saliency-guided cropping.** One window with the image aspect ratio is placed where the predicted saliency mass is largest and scored by the share of human fixations inside it (`--arm center` gives the centered-window baseline):

```
python crop_eval.py --arm model --model ta_hgv2b2_mlp --ckpt ckpts/mesal_s3408.pt --key student --dataset DATASET --dataset_dir DATA_DIR/ \
    --check 3 --out_dir results/crop/mesal_s3408/DATASET
python crop_eval.py --arm center --dataset DATASET --dataset_dir DATA_DIR/ --out_dir results/crop/center/DATASET
```

**Latency** (batch size 1, 384 × 384, one process per model). Each timed pass includes the fixed Gaussian blur and the upsampling of the map to 480 × 640:

```
# GPU: 50 warm-up passes, 5 trials of 500 synchronized passes, GMac with ptflops
python bench_latency.py --models ta_hgv2b2_mlp --size 384 384 --device cuda --idle_s 10 --pause_s 2 \
    --warmup 50 --iters 500 --trials 5 --macs 1 --out_json latency_cuda.json
# CPU, 6 threads: 10 warm-up passes, 5 trials of 100 passes
CUDA_VISIBLE_DEVICES= python bench_latency.py --models ta_hgv2b2_mlp --size 384 384 --device cpu --idle_s 10 --pause_s 2 \
    --threads 6 --warmup 10 --iters 100 --trials 5 --slow_ms 1000 --slow_iters 20 --macs 0 --out_json latency_cpu.json
```

**SALICON test maps.** Maps are written at 480 × 640, scaled by their maximum, and stored with 12-bit levels and a floor of one level, because 8-bit rounding sets many low-saliency pixels to zero and inflates KLD:

```
python gen_test.py --model ta_hgv2b2_mlp --ckpt ckpts/mesal_s3408.pt --key student --bits 16 --img_dir DATA_DIR/salicon/stimuli/test --out_dir test/16
python requant_test.py --src test/16/maps --bits 12 --out_dir test/12
```

`test/12/submission.zip` is uploaded to the SALICON challenge server.

## Citation

```
@article{umer2026mesal,
  author  = {Umer, Ayaz and Termritthikun, Chakkrit and Suwanwimolkul, Suwichaya and Gao, Lei and Lee, Ivan},
  title   = {{ME-Sal}: Efficient Saliency Prediction with an {MLP} Decoder and Two-Stage Distillation},
  year    = {2026},
  note    = {Under review}
}

@article{umer2022device,
  author  = {Umer, Ayaz and Termritthikun, Chakkrit and Qiu, Tie and Leong, Philip H. W. and Lee, Ivan},
  title   = {On-Device Saliency Prediction Based on Pseudoknowledge Distillation},
  journal = {IEEE Transactions on Industrial Informatics},
  volume  = {18},
  number  = {9},
  pages   = {6317--6325},
  year    = {2022},
  doi     = {10.1109/TII.2022.3153365}
}

@article{termritthikun2025semipkd,
  author  = {Termritthikun, Chakkrit and Umer, Ayaz and Suwanwimolkul, Suwichaya and Lee, Ivan},
  title   = {{Semi-PKD}: Semi-supervised Pseudoknowledge Distillation for Saliency Prediction},
  journal = {ICT Express},
  volume  = {11},
  number  = {2},
  pages   = {364--370},
  year    = {2025},
  doi     = {10.1016/j.icte.2024.11.004}
}
```

## Acknowledgments

This code builds on [PKD](https://github.com/chakkritte/PKD), [Semi-PKD](https://doi.org/10.1016/j.icte.2024.11.004), [SalNAS](https://doi.org/10.1016/j.engappai.2024.109030), [EEEA-Net](https://github.com/chakkritte/EEEA-Net), [EML-NET-Saliency](https://github.com/SenJia/EML-NET-Saliency), [SimpleNet](https://github.com/samyak0210/saliency), [MSI-Net](https://github.com/alexanderkroner/saliency), and [timm](https://github.com/huggingface/pytorch-image-models).

## License

Apache-2.0 License (see [LICENSE](LICENSE)).
