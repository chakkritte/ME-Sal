# ME-Sal: Multi-Layer Perceptron Decoder Distillation for Fast and Efficient Saliency Prediction

This is the official implementation of **ME-Sal**, a fast and efficient saliency prediction model that uses a Multi-Layer Perceptron (MLP)-based decoder and two-stage distillation, by [Chakkrit Termritthikun](https://chakkritte.github.io/cv/) and co-authors.

<p align="center">
  <img src="img/ME-Sal.png" alt="ME-Sal">
</p>

**This code is based on the implementation of [PKD](https://github.com/chakkritte/PKD), [EML-NET-Saliency](https://github.com/SenJia/EML-NET-Saliency), [SimpleNet](https://github.com/samyak0210/saliency), [MSI-Net](https://github.com/alexanderkroner/saliency), and [EEEA-Net](https://github.com/chakkritte/EEEA-Net).**

## Overview

- **MLP decoder.** A convolution-free decoder replaces the conventional CNN decoder in the FCN encoder-decoder framework. It uses three multi-scale encoder features with MLP, fusion, and upsampling operations. Compared with the CNN decoder, it reduces computations (1.70×), model parameters (1.24×), latency (1.23×), and power consumption (1.41×).
- **Stage 1: Self-PKD.** The teacher and student share the same backbone but use different decoders (CNN or MLP), giving four teacher-student combinations per backbone. The best combination is an EfficientNet-B4 teacher with a CNN decoder teaching an EfficientNet-B4 student with an MLP decoder.
- **Stage 2: KD.** The best Stage 1 student (EfficientNet-B4, MLP decoder) is promoted to teacher and transfers its knowledge to a compact student with an MLP decoder (e.g., EEEA-Net-C2). The final student is ME-Sal.
- **Evaluation.** Six saliency datasets (SALICON, MIT1003, CAT2000, PASCAL-S, DUT-OMRON, and OSIE) and five metrics (CC, KLD, NSS, SIM, and AUC).

## Prerequisite for server
 - Tested on Ubuntu OS version 20.04.4 LTS
 - Tested on Python 3.6.13
 - Tested on CUDA 11.6
 - Tested on PyTorch 1.10.2 and TorchVision 0.11.3
 - Tested on NVIDIA GeForce RTX 3060 (two cards)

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

### Creating new environments

```
conda create -n mesal python=3.6.13
conda activate mesal
conda install pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch
```

### Install Requirements

```
pip install -r requirements.txt --no-cache-dir
```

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
| `vKD.py`          | Stage 2 KD (ME-Sal)                                            | [KD-stage2_Table3.sh](script/KD-stage2_Table3.sh)                            |
| `KD.py`           | KD baseline (teacher without Stage 1 pretraining)              | [KD-Table3-2model.sh](script/KD-Table3-2model.sh)                            |
| `onestage.py`     | ME-Sal (single), all three models trained in one loop          | [1stage.sh](script/1stage.sh)                                                |
| `vKD2.py`         | Stage 2 KD for architecture transfer                           | [Arch_transfer_Table5.sh](script/Arch_transfer_Table5.sh)                    |
| `main-w.py`       | W<sub>ts</sub> ablation in Stage 1                             | [WeightTune_S1.sh](script/WeightTune_S1.sh)                                  |
| `vKD-w.py`        | W<sub>ts</sub> ablation in Stage 2                             | [WeightTune.sh](script/WeightTune.sh)                                        |
| `vKD-w-semi.py`   | Stage 2 with additional unlabeled data (MS-COCO, ImageNet, Food-101) | [Semi.sh](script/Semi.sh)                                              |
| `test_1.py`       | Latency and power measurement                                  | -                                                                            |

## Usage

All training commands for each table are in the [script](script/) folder. The Adam optimizer is used with a cosine annealing learning-rate scheduler and an initial learning rate of 0.0001.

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

### Architecture transfer (e.g., MIT1003)
```
# 1) Fine-tune the SALICON ME-Sal student without distillation
python main.py --mode NoKD --batch_size 16 --dataset mit1003 --student eeeac2_mlp --model_salicon_path vKD_efb4_mlp_eeeac2_mlp.pt --model_val_path Arch_mit1003_NoKD-model_eeeac2_mlp.pt

# 2) Stage 1: Self-PKD on the target dataset
python main.py --batch_size 16 --dataset mit1003 --teacher efb4 --student efb4_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path Arch_mit1003_model_self-PKD_efb4_mlp.pt

# 3) Stage 2: KD on the target dataset
python vKD2.py --dataset mit1003 --batch_size 16 --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Arch_mit1003_model_self-PKD_efb4_mlp.pt --model_salicon_path_student Arch_mit1003_NoKD-model_eeeac2_mlp.pt --model_val_path Arch_mit1003_eeeac2_KDrd2.pt
```

## Results

### Stage 2 on SALICON validation set (Student: EEEA-Net-C2 with MLP decoder)

|   **Method**    | **Teacher (MLP)**  |  **CC**↑   |  **KLD**↓  |  **NSS**↑  |  **SIM**↑  |  **AUC**↑  |
|:---------------:|:------------------:|:----------:|:----------:|:----------:|:----------:|:----------:|
| No distillation |         -          |   0.8995   |   0.2025   |   1.9184   |   0.7914   |   0.8707   |
|       KD        |  EfficientNet-B4   |   0.8990   |   0.2085   |   1.9236   |   0.7914   |   0.8713   |
|       PKD       |  EfficientNet-B4   |   0.9049   |   0.1970   |   1.9318   |   0.7976   | **0.8754** |
| ME-Sal (single) |  EfficientNet-B4   |   0.9046   |   0.1923   |   1.9338   |   0.7961   |   0.8711   |
| **ME-Sal (ours)** | EfficientNet-B4† | **0.9081** | **0.1886** | **1.9414** | **0.8003** |   0.8728   |

† SALICON pre-trained teacher from Stage 1. Compared with no distillation, ME-Sal improves CC (0.96%), KLD (7.37%), NSS (1.20%), SIM (1.12%), and AUC (0.24%).

### SALICON benchmark (official test server)

| **Model**     | **sAUC**↑ | **IG**↑ | **NSS**↑ | **CC**↑ | **AUC**↑ | **SIM**↑ | **KLD**↓ | **RTX 3060 GPU (ms)** | **i7-11700F CPU (ms)** |
|:-------------:|:---------:|:-------:|:--------:|:-------:|:--------:|:--------:|:--------:|:---------------------:|:----------------------:|
| SimpleNet     | 0.743     | 0.880   | 1.960    | 0.907   | 0.869    | 0.793    | 0.201    | 40.6                  | 389.1                  |
| EML-NET       | 0.746     | 0.736   | 2.050    | 0.886   | 0.866    | 0.780    | 0.520    | 25.3                  | 236.2                  |
| PKD           | 0.744     | 0.887   | 1.967    | 0.905   | 0.868    | 0.793    | 0.201    | 7.6                   | 43.3                   |
| FastSal       | 0.732     | 0.770   | 1.845    | 0.874   | 0.863    | 0.768    | 0.288    | 4.2                   | 25.1                   |
| **ME-Sal (ours)** | 0.745 | **0.894** | 1.977  | **0.907** | 0.868  | 0.794    | **0.198** | 6.2                  | 25.2                   |

### Architecture transfer (two-stage distillation, validation set)

| **Dataset** |  **CC**↑  | **KLD**↓  | **NSS**↑  | **SIM**↑  | **AUC**↑  |
|:-----------:|:---------:|:---------:|:---------:|:---------:|:---------:|
| MIT1003     | 0.7657    | 0.5793    | 2.7385    | 0.6201    | 0.9114    |
| CAT2000     | 0.8722    | 0.2913    | 2.4085    | 0.7467    | 0.9001    |
| OSIE        | 0.8275    | 0.4771    | 3.5071    | 0.6657    | 0.9253    |
| PASCAL-S    | 0.8352    | 0.4476    | 2.8158    | 0.6790    | 0.9015    |
| DUT-OMRON   | 0.7907    | 0.4863    | 3.2820    | 0.6486    | 0.9252    |

Commands for each dataset are in [script/Arch_transfer_Table5.sh](script/Arch_transfer_Table5.sh).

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
