from loss import *
import data
from argparse import ArgumentParser
from models.backbone import *
import torch
import torch.nn as nn
from utils import AverageMeter
import time
import sys
import os
from ptflops import get_model_complexity_info


from torch.utils.data import DataLoader, ConcatDataset
import torchvision.datasets as dset
from torchvision import transforms
from PIL import Image, ImageOps



import warnings

warnings.filterwarnings("ignore")

import torch.nn.functional as F

parser = ArgumentParser()
parser.add_argument("--learning_rate", type=float, default=0.0001)
parser.add_argument("--batch_size_mul", type=int, default=1)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--dataset_dir", type=str, default="data/")
parser.add_argument('--input_size_h',default=384, type=int)
parser.add_argument('--input_size_w',default=384, type=int)
parser.add_argument('--no_workers',default=8, type=int)
parser.add_argument('--no_epochs',default=10, type=int)
parser.add_argument('--log_interval',default=20, type=int)
parser.add_argument('--lr_sched',default=True, type=bool)
parser.add_argument('--model_val_path',default="vKD_model_ofa595mlp_mbv3mlp.pt", type=str)
parser.add_argument('--model_salicon_path',default="efb4_efb4_mlp.pt", type=str)


parser.add_argument('--kldiv',default=True, type=bool)
parser.add_argument('--cc',default=True, type=bool)
parser.add_argument('--nss',default=False, type=bool)
parser.add_argument('--sim',default=False, type=bool)
parser.add_argument('--l1',default=False, type=bool)
parser.add_argument('--auc',default=True, type=bool)

parser.add_argument('--alpha',default=0.9, type=float)


parser.add_argument('--kldiv_coeff',default=1.0, type=float)
parser.add_argument('--cc_coeff',default=1.0, type=float) ####
parser.add_argument('--sim_coeff',default=-1.0, type=float)#
parser.add_argument('--nss_coeff',default=1.0, type=float)
parser.add_argument('--l1_coeff',default=1.0, type=float)
parser.add_argument('--auc_coeff',default=1.0, type=float)



parser.add_argument('--dataset',default="salicon", type=str)

parser.add_argument('--student',default="eeeac2", type=str)
parser.add_argument('--teacher',default="ofa595", type=str)

parser.add_argument('--readout',default="simple", type=str)
parser.add_argument('--output_size', default=(480, 640))

parser.add_argument('--mode',default="kd", type=str)
parser.add_argument('--seed',default=3407, type=int)

parser.add_argument('--unlabel',default="imval", type=str)
parser.add_argument('--unlabel_path',default="/mnt/nvme1/proj/datasets/mscoco", type=str)
parser.add_argument('--ema', default=0.0, type=float, help='EMA decay of the student weights (e.g. 0.999); 0 (default) = off. '
                    'When on, the EMA student is validated and saved under the key student')
parser.add_argument('--ema_target_w', default=0.0, type=float, help='unlabeled target = (1-w) teacher + w EMA student (Semi-PKD: 0.5); needs --ema')
parser.add_argument('--unl_aug', default='trivial', choices=['trivial', 'simple'], help="unlabeled augmentation: 'trivial' (default, 2025) "
                    "= flip + color jitter + TrivialAugmentWide; 'simple' = flip + color jitter (Semi-PKD)")
parser.add_argument('--fp32_loss', default=0, type=int, help='1 = compute the losses in float32 outside autocast (fp16 map sums can overflow)')
parser.add_argument('--loss_mode', default='legacy', choices=['legacy', 'balanced'],
                    help="legacy (default); balanced = R16: labeled gt_w*D(P,G) + t_w*D(P,T) + nss_sig_coeff*(1-sigmoid(NSS)), "
                         "unlabeled D(P, target), D = KLD + (1-CC), float32 (loss_r16.py); --alpha unused")
parser.add_argument('--gt_w', default=1.0, type=float, help='balanced mode: weight of D(P, GT)')
parser.add_argument('--t_w', default=1.0, type=float, help='balanced mode: weight of D(P, teacher) on labeled images')
parser.add_argument('--nss_sig_coeff', default=0.0, type=float, help='balanced mode: weight of 1 - sigmoid(NSS) on labeled images')
parser.add_argument('--teacher_ckpts', default='', type=str,
                    help='comma-separated Stage 1 checkpoints (key student): teacher = mean of their maps; overrides --model_salicon_path')
parser.add_argument('--grad_clip', default=0.0, type=float, help='> 0: clip the gradient norm (after unscaling); 0 = off')
parser.add_argument('--unl_hw', nargs=2, type=int, default=[288, 384],
                    help='unlabeled (MS-COCO) input height and width; default 288 384 (2025); the labeled SALICON input is 384 x 384')
parser.add_argument('--amp', default='fp16', choices=['fp16', 'bf16', 'off'],
                    help='autocast precision of forward passes: fp16 (default, 2025, with GradScaler), bf16 (no scaler), off (float32, TF32 matmul)')
parser.add_argument('--diag', default=0, type=int, help='> 0: print a DIAG line every N optimizer steps and on anomalies; dump state before the first spike')
parser.add_argument('--bench_steps', default=0, type=int, help='> 0: time this many labeled and unlabeled steps (after 5 warm-up), print, exit')
parser.add_argument('--fix_seed', default=0, type=int, help='1 = seed Python, NumPy and PyTorch with --seed (default 0 = 2025 behavior, unseeded)')

args = parser.parse_args()

########### to fix the seeds
def fix_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 1:
        torch.cuda.manual_seed_all(seed)
    else: 
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

AMP_ON = args.amp != 'off'
AMP_DT = torch.bfloat16 if args.amp == 'bf16' else torch.float16
if args.amp == 'bf16':  # torch 2.0.1 has no CUDA bf16 bilinear upsample: run it in float32
    _interp = F.interpolate
    def _interp_bf16(x, *a, **k):
        return _interp(x.float(), *a, **k).to(x.dtype) if x.dtype == torch.bfloat16 else _interp(x, *a, **k)
    F.interpolate = _interp_bf16
    torch.nn.functional.interpolate = _interp_bf16
if args.amp == 'off':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
import r16_diag
DIAG = r16_diag.Diag(args) if (args.diag > 0 or args.bench_steps > 0) else None

#fix_seed(args.seed)
if args.fix_seed:
    fix_seed(args.seed)

def model_load_state_dict(student , teacher, path_state_dict):
    if args.mode == "kd":
        student.load_state_dict(torch.load(path_state_dict)["student"], strict=True)
        teacher.load_state_dict(torch.load(path_state_dict)["teacher"], strict=True)
        print("loaded pre-trained student and teacher")
    else: 
        student.load_state_dict(torch.load(path_state_dict)["student"], strict=True)
        print("loaded pre-trained student")

def loss_func(pred_map, gt, fixations, args):
    loss = torch.FloatTensor([0.0]).cuda()
    criterion = nn.L1Loss()
  
    if args.kldiv:
        loss += args.kldiv_coeff * kldiv(pred_map, gt)
    if args.cc:
        loss += args.cc_coeff * (1-cc(pred_map, gt))  ########
    if args.nss:
        loss += args.nss_coeff * nss(pred_map, fixations)
    if args.l1:
        loss += args.l1_coeff * criterion(pred_map, gt)
    if args.sim:
        loss += args.sim_coeff * similarity(pred_map, gt)
    if args.auc:
        loss += args.auc_coeff * (1-auc_judd(pred_map, fixations)) ######
   
    return loss

def loss_func_un(pred_map, gt, fixations, args):
    loss = torch.FloatTensor([0.0]).cuda()
    if args.kldiv:
        loss += args.kldiv_coeff * kldiv(pred_map, gt)
    if args.cc:
        loss += args.cc_coeff * (1-cc(pred_map, gt))  ########
    return loss


if args.dataset != "salicon":
    args.output_size = (384, 384)

if args.student == "eeeac2":
    student = EEEAC2_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "eeeac2_mlp":
    student = EEEAC2_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "eeeac1":
    student = EEEAC1(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "ofa595":
    student = OFA595_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "ofa595_mlp":
    student = OFA595_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "mbv2":
    student = MobileNetV2(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "mbv3":
    student = MobileNetV3_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "mbv3_mlp":
    student = MobileNetV3_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "mbv3_1k":
    student = MobileNetV3_1k_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "mbv3_1k_mlp":
    student = MobileNetV3_1k_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "efb0":
    student = EfficientNet_cnn(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "efb0_mlp":
    student = EfficientNet_mlp(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "efb4":
    student = EfficientNetB4_cnn(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "efb4_mlp":
    student = EfficientNetB4_mlp(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "efb7":
    student = EfficientNetB7(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "ghostnet":
    student = GhostNet_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "ghostnet_mlp":
    student = GhostNet_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student == "rest":
    student = ResT(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)

if args.teacher == "ofa595":
    teacher = OFA595_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "ofa595_mlp":
    teacher = OFA595_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "eeeac2":
    teacher = EEEAC2_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "eeeac2_mlp":
    teacher = EEEAC2_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "tresnet":
    teacher = tresnet(num_channels=3, train_enc=True, load_weight=1, pretrained='1k', output_size=args.output_size)
elif args.teacher == "mbv3":
    teacher = MobileNetV3_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "mbv3_mlp":
    teacher = MobileNetV3_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "mbv3_1k":
    teacher = MobileNetV3_1k_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "mbv3_1k_mlp":
    teacher = MobileNetV3_1k_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "efb0":
    teacher = EfficientNet_cnn(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "efb0_mlp":
    teacher = EfficientNet_mlp(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "efb4":
    teacher = EfficientNetB4_cnn(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "efb4_mlp":
    teacher = EfficientNetB4_mlp(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "efb7":
    teacher = EfficientNetB7(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "ghostnet":
    teacher = GhostNet_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "ghostnet_mlp":
    teacher = GhostNet_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.teacher == "pnas":
    teacher = PNASModel(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size)
elif args.teacher == "vgg":
    teacher = VGGModel(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size)

def _timm_auto(name):  # R18: 'ta_<key>' (CNN decoder) or 'ta_<key>_mlp' (MLP decoder), keys in models.backbone.TIMM_AUTO (as vKD.py)
    k, dec = (name[3:-4], 'MLP') if name.endswith('_mlp') else (name[3:], 'CNN')
    return globals()['TA_%s_%s' % (k, dec)](num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)

if args.student.startswith("ta_"):
    student = _timm_auto(args.student)
if args.teacher.startswith("ta_"):
    teacher = _timm_auto(args.teacher)

torch.multiprocessing.freeze_support()

print(args.dataset)

if args.dataset == 'salicon':
    args.output_size = [480, 640]
    args.input_size = 384
    train_dataset = data.SaliconDataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.SaliconDataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

elif args.dataset == 'mit1003':
    args.output_size = [384, 384]
    args.input_size = 384
    train_dataset = data.Mit1003Dataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.Mit1003Dataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

elif args.dataset == 'cat2000':
    args.output_size = [384, 384]
    args.input_size = 384
    train_dataset = data.CAT2000Dataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.CAT2000Dataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

elif args.dataset == 'pascals':
    args.output_size = [384, 384]
    args.input_size = 384
    train_dataset = data.PASCALSDataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.PASCALSDataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

elif args.dataset == 'osie':
    args.output_size = [384, 384]
    args.input_size = 384
    train_dataset = data.OSIEDataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.OSIEDataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

elif args.dataset == 'dutomron':
    args.output_size = [384, 384]
    args.input_size = 384
    train_dataset = data.DUTOMRONDataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.DUTOMRONDataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

elif args.dataset == 'fiwi':
    args.output_size = [384, 384]
    args.input_size = 384
    train_dataset = data.FIWIDataset(args.dataset_dir, train=True, input_size_h=args.input_size, input_size_w=args.input_size)
    val_dataset = data.FIWIDataset(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.no_workers, pin_memory=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.no_workers, pin_memory=True)


class MSCOCO(DataLoader):
    def __init__(self, data_path, train=False, exten='.jpg', input_size_h=256, input_size_w=256):
        self.data_path = data_path
        self.train = train
        self.img_dir  = self.data_path
        self.img_ids = [nm.split(".")[0] for nm in os.listdir(self.img_dir)]

        self.exten = exten
        self.input_size_h = input_size_h
        self.input_size_w = input_size_w
        self.gt_size = [640,480]
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]

        self.img_transform = transforms.Compose([
            transforms.Resize((self.input_size_h, self.input_size_w)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
            transforms.TrivialAugmentWide(num_magnitude_bins=31),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])
        if args.unl_aug == 'simple':
            self.img_transform = transforms.Compose([t for t in self.img_transform.transforms
                                                     if not isinstance(t, transforms.TrivialAugmentWide)])
        
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_path = os.path.join(self.img_dir, img_id + self.exten)
        img = Image.open(img_path).convert('RGB')
        img = self.img_transform(img)
        return img, torch.FloatTensor([0])
    
    def __len__(self):
        return len(self.img_ids)    


def get_imagenet_queue(args, tmp_data_dir):
    data_dir = os.path.join(tmp_data_dir, '')
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    
    val_augment = [transforms.Resize([288,384]),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
                    transforms.TrivialAugmentWide(num_magnitude_bins=31),
                    transforms.ToTensor(),
                    normalize,]

    valid_data = dset.ImageFolder(data_dir, transforms.Compose(val_augment))
    valid_queue = torch.utils.data.DataLoader(valid_data, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=args.no_workers)
    return valid_queue

def create_dataset_mscoco(args):
    args.input_size = list(args.unl_hw)
    
    paths = {
        'mscoco-u': "/unlabeled2017",
        'mscoco-u-t': "/unlabeled2017",
        'mscoco-t': "/train2017",
        'mscoco-v': "/val2017",
        'mscoco-test': "/test2017",
        'food101': "/mnt/nvme1/proj/datasets/food-101/images/",
        'imval': "/mnt/nvme1/proj/datasets/imagenet/ILSVRC2015/Data/CLS-LOC/val",
        'imtest': "/mnt/nvme1/proj/datasets/imagenet/ILSVRC2015/Data/CLS-LOC/test",
        'inatval' : '/mnt/nvme1/proj/datasets/iNaturalist/val/'
    }
    
    if args.unlabel == 'food101' or args.unlabel == 'imval' or args.unlabel == 'inatval' :
        return get_imagenet_queue(args, paths[args.unlabel])
        
    path = args.unlabel_path + paths[args.unlabel]

    exten='.jpg' #'.png'
    if args.unlabel == 'imtest':
        path = paths[args.unlabel]
        exten='.JPEG'
        
    mscoco_dataset = MSCOCO(path, train=True, exten=exten, input_size_h=args.input_size[0], input_size_w=args.input_size[1])

    if args.unlabel == 'mscoco-u-t':
        path_t = args.unlabel_path + "/train2017"
        mscoco_dataset_t = MSCOCO(path_t, train=True, input_size_h=args.input_size[0], input_size_w=args.input_size[1])

        mscoco_loader = DataLoader(
            ConcatDataset([mscoco_dataset, mscoco_dataset_t]),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.no_workers,
            pin_memory=True
        )
    else: 
        mscoco_loader = torch.utils.data.DataLoader(mscoco_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.no_workers, pin_memory=True)
    return mscoco_loader


unlabeled_loader = create_dataset_mscoco(args)

if args.dataset != "salicon":
    args.output_size = (384, 384)

# if args.dataset != "salicon":
#      model_load_state_dict(student , teacher, args.model_salicon_path)

#if using pre-trained ImageNet disable below line
if args.teacher_ckpts:
    import copy
    class MeanTeacher(nn.Module):
        """Fixed training-time teacher: mean of the saliency maps of several Stage 1 networks."""
        def __init__(self, nets):
            super().__init__()
            self.nets = nn.ModuleList(nets)
        def forward(self, x):
            return torch.stack([n(x) for n in self.nets], 0).mean(0)
    _nets = []
    for c in args.teacher_ckpts.split(','):
        t = copy.deepcopy(teacher)
        t.load_state_dict(torch.load(c, map_location='cpu')["student"], strict=True)
        _nets.append(t)
    teacher = MeanTeacher(_nets)
    print("teacher = mean of", len(_nets), "Stage 1 networks:", args.teacher_ckpts)
else:
    teacher.load_state_dict(torch.load(args.model_salicon_path)["student"], strict=True)

# print("Teacher:")
# macs, params = get_model_complexity_info(teacher, (3, args.input_size, args.input_size), as_strings=True,
#                                         print_per_layer_stat=False, verbose=False)
# print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
# print('{:<30}  {:<8}'.format('Number of parameters: ', params))

# print("Student:")
# macs, params = get_model_complexity_info(student, (3, args.input_size, args.input_size), as_strings=True,
#                                         print_per_layer_stat=False, verbose=False)
# print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
# print('{:<30}  {:<8}'.format('Number of parameters: ', params))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.device_count() > 1:
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    student = nn.DataParallel(student)
    if args.mode == "kd":
        teacher = nn.DataParallel(teacher)

student.to(device)

if args.mode == "kd":
    teacher.to(device)
else: 
    teacher = None

if args.mode == "kd":
    params_group = [
        #{"params": list(filter(lambda p: p.requires_grad, teacher.parameters())), "lr" : args.learning_rate },
        {"params": list(filter(lambda p: p.requires_grad, student.parameters())), "lr" : args.learning_rate *10 },
    ]
else : 
    params_group = [
        {"params": list(filter(lambda p: p.requires_grad, student.parameters())), "lr" : args.learning_rate*10 },
    ]

# optimizer=torch.optim.AdamW(params_group,weight_decay=0.1)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.no_epochs))

optimizer = torch.optim.AdamW(params_group)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.no_epochs))

print(device)

def validate(model, loader, epoch, device):
    model.eval()
    tic = time.time()
    cc_loss = AverageMeter()
    kldiv_loss = AverageMeter()
    nss_loss = AverageMeter()
    sim_loss = AverageMeter()
    auc_loss = AverageMeter()
    
    for (img, gt, fixations) in loader:
        img = img.to(device)
        gt = gt.to(device)
        fixations = fixations.to(device)
        
        pred_map = model(img)

        cc_loss.update(cc(pred_map, gt))    
        kldiv_loss.update(kldiv(pred_map, gt))    
        nss_loss.update(nss(pred_map, fixations))    
        sim_loss.update(similarity(pred_map, gt))    
        auc_loss.update(auc_judd(pred_map, fixations))    

    print('[{:2d},   val] CC : {:.5f}, KLDIV : {:.5f}, NSS : {:.5f}, SIM : {:.5f}, AUC : {:.5f}  time:{:3f} minutes'.format(epoch, cc_loss.avg, kldiv_loss.avg, nss_loss.avg, sim_loss.avg, auc_loss.avg, (time.time()-tic)/60))
    sys.stdout.flush()
    
    return cc_loss.avg + nss_loss.avg + sim_loss.avg + (1-kldiv_loss.avg) + auc_loss.avg

def train(student, optimizer, loader, epoch, device, args, teacher):
    student.train()
    if args.mode == "kd":
        #teacher.train()
        teacher.eval()
    tic = time.time()
    
    total_loss = 0.0
    cur_loss = 0.0
    hard_loss=0
    soft_loss=0

    KLD=nn.KLDivLoss(reduction="mean")
    L1=nn.L1Loss(reduction='mean')
    MSE=nn.MSELoss(reduction="mean")
    BCE=nn.BCEWithLogitsLoss()
    #KLD=nn.kl_div()
    #NLL=nn.NLLLoss(reduction='mean')

    temp=1   # increase temp when remove sigmoid from head and use in loss
    alpha= args.alpha

    for idx, (img, gt, fixations) in enumerate(loader):
        img = img.to(device)
        gt = gt.to(device)
        fixations = fixations.to(device)

        optimizer.zero_grad()


        if args.mode == "kd":
            with torch.autocast('cuda', enabled=AMP_ON, dtype=AMP_DT):
                with torch.no_grad():
                    pred_map = teacher(img)
                #loss = loss_func(pred_map, gt, fixations, args)
        
        with torch.autocast('cuda', enabled=AMP_ON, dtype=AMP_DT):
            pred_map_student = student(img)
        if args.mode == "kd" and args.loss_mode == 'balanced':
            import loss_r16
            final_loss, loss_1, loss_2 = loss_r16.balanced(pred_map_student, gt, pred_map, fixations,
                                                           args.gt_w, args.t_w, args.nss_sig_coeff)
        with torch.autocast('cuda', enabled=AMP_ON and not args.fp32_loss, dtype=AMP_DT):
            if args.fp32_loss and args.mode == "kd" and args.loss_mode == 'legacy':
                pred_map_student, pred_map = pred_map_student.float(), pred_map.float()
            if args.mode == "kd" and args.loss_mode == 'balanced':
                pass
            elif args.mode == "kd":

                loss_1=loss_func(pred_map_student, gt, fixations, args)  # use sigmoid here 
                #loss_2=BCE(pred_map_student / temp, pred_map.detach() / temp) # dont use sigmoid if you remove head
                loss_2=kldiv(pred_map_student / temp, pred_map.detach() / temp)
                #loss_2=L1(pred_map_student / temp, pred_map.detach() / temp)

                final_loss=((1-alpha) * loss_1) + ((alpha*temp*temp) * loss_2)
            

                # final_loss = ((1-alpha)*(loss_func(pred_map_student, gt, fixations, args)) 
                #              + ((alpha*temp*temp)*(MSE(pred_map_student / temp, pred_map.detach() / temp))))
                
                # final_loss = ((1-alpha)*(MSE(pred_map_student, gt)) 
                #              + ((alpha*temp*temp)*(KLD(F.log_softmax(pred_map_student / temp), F.softmax(pred_map.detach() / temp)))))
                
                # final_loss = ((1-alpha)*(loss_func(pred_map_student, gt, fixations, args)) 
                #               + ((alpha*temp*temp)*(KLD(torch.log(pred_map_student) / temp, pred_map.detach() / temp))))

            else :
                loss_s = loss_func(pred_map_student, gt, fixations, args)

        if args.mode == "kd":
            #scaler.scale(loss + loss_s).backward()
            scaler.scale((final_loss)/args.batch_size_mul).backward()
        
        else:
            #scaler.scale(loss_s).backward()
            scaler.scale(loss_s/args.batch_size_mul).backward()

        if args.mode == "kd":
            total_loss += final_loss.item()
            hard_loss+=loss_1.item()
            soft_loss+=loss_2.item()
            cur_loss += final_loss.item()
        else: 
            total_loss += loss_s.item()
            cur_loss += loss_s.item()
        
        if idx % args.batch_size_mul == 0:
            _gn = None
            if DIAG is not None:
                scaler.unscale_(optimizer)
                _gn = r16_diag.grad_norm(student)
            if args.grad_clip > 0:
                if DIAG is None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema_update(student)
            if DIAG is not None:
                DIAG.step('lab', epoch, idx, final_loss, _gn, scaler, student, optimizer, img, pred_map_student, pred_map)


        if idx%args.log_interval==(args.log_interval-1):
            print('[{:2d}, {:5d}] avg_loss : {:.5f}, time:{:3f} minutes'.format(epoch, idx, cur_loss/args.log_interval, (time.time()-tic)/60))
            cur_loss = 0.0
            sys.stdout.flush()
    
    print('[{:2d}, train] avg_loss : {:.5f} hard_loss : {:.5f} soft_loss : {:.5f}'.format(epoch, total_loss/len(loader),hard_loss/len(loader),soft_loss/len(loader)))
    sys.stdout.flush()

    return total_loss/len(loader)

def train_unlabel(student, optimizer, loader, epoch, device, args, teacher):
    student.train()
    if args.mode == "kd":
        teacher.eval()
    tic = time.time()
    
    total_loss = 0.0
    cur_loss = 0.0
    hard_loss=0
    soft_loss=0

    temp=1   # increase temp when remove sigmoid from head and use in loss
    alpha= args.alpha

    for idx, (img, _) in enumerate(loader):
        img = img.to(device)

        optimizer.zero_grad()

        if args.mode == "kd":
            with torch.autocast('cuda', enabled=AMP_ON, dtype=AMP_DT):
                with torch.no_grad():
                    pred_map = teacher(img)

        if ema_model is not None and args.ema_target_w > 0:
            with torch.no_grad(), torch.autocast('cuda', enabled=AMP_ON, dtype=AMP_DT):
                pred_map = (1 - args.ema_target_w) * pred_map + args.ema_target_w * ema_model(img)
        with torch.autocast('cuda', enabled=AMP_ON, dtype=AMP_DT):
            pred_map_student = student(img)
        with torch.autocast('cuda', enabled=AMP_ON and not args.fp32_loss, dtype=AMP_DT):
            if args.fp32_loss:
                pred_map_student, pred_map = pred_map_student.float(), pred_map.float()
            if args.mode == "kd":

                # loss_1=loss_func(pred_map_student, gt, fixations, args)  # use sigmoid here 
                if args.loss_mode == 'balanced':
                    import loss_r16
                    final_loss = loss_r16.dist(pred_map_student, pred_map.detach())
                else:
                    final_loss = loss_func_un(pred_map_student, pred_map, _, args)
                #(args.kldiv_coeff * kldiv(pred_map, pred_map.detach()) )+ (args.cc_coeff * (1-cc(pred_map, pred_map.detach())))
            # else :
            #     loss_s = loss_func(pred_map_student, gt, fixations, args)

        if args.mode == "kd":
            scaler.scale((final_loss)/args.batch_size_mul).backward()
        
        # else:
        #     scaler.scale(loss_s/args.batch_size_mul).backward()

        if args.mode == "kd":
            total_loss += final_loss.item()
            hard_loss+=final_loss.item()
            soft_loss+=final_loss.item()
            cur_loss += final_loss.item()
        # else: 
        #     total_loss += loss_s.item()
        #     cur_loss += loss_s.item()
        
        if idx % args.batch_size_mul == 0:
            _gn = None
            if DIAG is not None:
                scaler.unscale_(optimizer)
                _gn = r16_diag.grad_norm(student)
            if args.grad_clip > 0:
                if DIAG is None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema_update(student)
            if DIAG is not None:
                DIAG.step('unl', epoch, idx, final_loss, _gn, scaler, student, optimizer, img, pred_map_student, pred_map)


        if idx%args.log_interval==(args.log_interval-1):
            print('[{:2d}, {:5d}] avg_loss : {:.5f}, time:{:3f} minutes'.format(epoch, idx, cur_loss/args.log_interval, (time.time()-tic)/60))
            cur_loss = 0.0
            sys.stdout.flush()
    
    print('[{:2d}, train] avg_loss : {:.5f} hard_loss : {:.5f} soft_loss : {:.5f}'.format(epoch, total_loss/len(loader),hard_loss/len(loader),soft_loss/len(loader)))
    sys.stdout.flush()

    return total_loss/len(loader)


def save_state_dict(student , teacher, args):
    if torch.cuda.device_count() > 1: 
        if args.mode == "kd":
            params = {
                'student': student.module.state_dict(),
                'teacher': teacher.module.state_dict()
            }
        else :
            params = {
                'student': student.module.state_dict()
            }
    else :
        if args.mode == "kd":
            params = {
                'student': student.state_dict(),
                'teacher': teacher.state_dict()
            }
        else :
            params = {
                'student': student.state_dict(),
            }
    torch.save(params, args.model_val_path)

scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == 'fp16'))

ema_model = None
if args.ema > 0:
    import copy
    ema_model = copy.deepcopy(student.module if hasattr(student, 'module') else student).eval()
    for q in ema_model.parameters():
        q.requires_grad_(False)

@torch.no_grad()
def ema_update(net):
    if ema_model is None:
        return
    src = net.module if hasattr(net, 'module') else net
    for q, w in zip(ema_model.parameters(), src.parameters()):
        q.mul_(args.ema).add_(w.detach(), alpha=1 - args.ema)
    for q, w in zip(ema_model.buffers(), src.buffers()):
        q.copy_(w)

# with torch.no_grad():
#     _ = validate(teacher, val_loader, 0, device)

for epoch in range(0, args.no_epochs):
    if args.bench_steps > 0:
        for _fn, _ld in ((train, train_loader), (train_unlabel, unlabeled_loader)):
            try:
                _fn(student, optimizer, _ld, epoch, device, args, teacher)
            except r16_diag.PhaseDone:
                pass
        sys.exit(0)
    _ = train(student, optimizer , train_loader, epoch, device, args, teacher)
    _ = train_unlabel(student, optimizer , unlabeled_loader, epoch, device, args, teacher)

    if args.lr_sched:
        scheduler.step()

    with torch.no_grad():
        if args.mode == "kd":
            _ = validate(teacher, val_loader, epoch, device)
            cc_loss = validate(student if ema_model is None else ema_model, val_loader, epoch, device)
        else :
            cc_loss = validate(student, val_loader, epoch, device)

        if epoch == 0 :
            best_loss = cc_loss
        if best_loss <= cc_loss:
            best_loss = cc_loss
            print('[{:2d},  save, {}]'.format(epoch, args.model_val_path))
            save_state_dict(student if ema_model is None else ema_model, teacher, args)
        print()
