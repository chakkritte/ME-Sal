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
import warnings
warnings.filterwarnings("ignore")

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
parser.add_argument('--model_val_path',default="model.pt", type=str)
parser.add_argument('--model_salicon_path',default="model_salicon.pt", type=str)

parser.add_argument('--kldiv',default=True, type=bool)
parser.add_argument('--cc',default=True, type=bool)
parser.add_argument('--nss',default=False, type=bool)
parser.add_argument('--sim',default=False, type=bool)
parser.add_argument('--l1',default=False, type=bool)
parser.add_argument('--auc',default=True, type=bool)

parser.add_argument('--kldiv_coeff',default=1.0, type=float)
parser.add_argument('--cc_coeff',default=1.0, type=float)
parser.add_argument('--sim_coeff',default=1.0, type=float)
parser.add_argument('--nss_coeff',default=1.0, type=float)
parser.add_argument('--l1_coeff',default=1.0, type=float)
parser.add_argument('--auc_coeff',default=1.0, type=float)

parser.add_argument('--dataset',default="salicon", type=str)

parser.add_argument('--student',default="eeeac2", type=str)
parser.add_argument('--student1',default="eeeac2", type=str)
parser.add_argument('--teacher',default="ofa595", type=str)

parser.add_argument('--readout',default="simple", type=str)
parser.add_argument('--output_size', default=(480, 640))

parser.add_argument('--mode',default="kd", type=str)
parser.add_argument('--seed',default=3407, type=int)
parser.add_argument('--accum_fix',default=0, type=int,
                    help='1: accumulate gradients over batch_size_mul mini-batches. The default (0) keeps the original loop, which '
                         'zeroes the gradients every mini-batch, so only every batch_size_mul-th mini-batch updates the model')

parser.add_argument('--alpha1',default=0.5, type=float,
                    help='weight of the soft (teacher) loss of the compact student1; 0.5 reproduces the R1 single arm')
parser.add_argument('--amp', default='fp16', choices=['fp16', 'bf16'],
                    help='autocast dtype; bf16: no GradScaler, float32 losses (as main.py and vKD.py)')
args = parser.parse_args()
AMP_DT = torch.bfloat16 if args.amp == 'bf16' else torch.float16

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
        loss += args.cc_coeff * (1-cc(pred_map, gt)) ## 
    if args.nss:
        loss += args.nss_coeff * nss(pred_map, fixations)
    if args.l1:
        loss += args.l1_coeff * criterion(pred_map, gt)
    if args.sim:
        loss += args.sim_coeff * similarity(pred_map, gt)
    if args.auc:
        loss += args.auc_coeff * (1-auc_judd(pred_map, fixations)) ##
            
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

if args.student1 == "eeeac2":
    student1 = EEEAC2_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "eeeac2_mlp":
    student1 = EEEAC2_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "eeeac1":
    student1 = EEEAC1(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "ofa595":
    student1 = OFA595_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "ofa595_mlp":
    student1 = OFA595_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "mbv2":
    student1 = MobileNetV2(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "mbv3":
    student1 = MobileNetV3_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "mbv3_mlp":
    student1 = MobileNetV3_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "mbv3_1k":
    student1 = MobileNetV3_1k_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "mbv3_1k_mlp":
    student1 = MobileNetV3_1k_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "efb0":
    student1 = EfficientNet_cnn(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "efb0_mlp":
    student1 = EfficientNet_mlp(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "efb4":
    student1 = EfficientNetB4_cnn(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "efb4_mlp":
    student1 = EfficientNetB4_mlp(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "efb7":
    student1 = EfficientNetB7(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "ghostnet":
    student1 = GhostNet_CNN(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "ghostnet_mlp":
    student1 = GhostNet_MLP(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
elif args.student1 == "rest":
    student1 = ResT(num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)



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

def _timm_auto(name):  # R18: 'ta_<key>' (CNN decoder) or 'ta_<key>_mlp' (MLP decoder), keys in models.backbone.TIMM_AUTO
    k, dec = (name[3:-4], 'MLP') if name.endswith('_mlp') else (name[3:], 'CNN')
    return globals()['TA_%s_%s' % (k, dec)](num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)

if args.teacher.startswith("ta_"):
    teacher = _timm_auto(args.teacher)
if args.student.startswith("ta_"):
    student = _timm_auto(args.student)
if args.student1.startswith("ta_"):
    student1 = _timm_auto(args.student1)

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

if args.dataset != "salicon":
    args.output_size = (384, 384)

if args.dataset != "salicon":
    model_load_state_dict(student , teacher, args.model_salicon_path)

print("Teacher:")
macs, params = get_model_complexity_info(teacher, (3, args.input_size, args.input_size), as_strings=True,
                                        print_per_layer_stat=False, verbose=False)
print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
print('{:<30}  {:<8}'.format('Number of parameters: ', params))

print("Student:")
macs, params = get_model_complexity_info(student, (3, args.input_size, args.input_size), as_strings=True,
                                        print_per_layer_stat=False, verbose=False)
print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
print('{:<30}  {:<8}'.format('Number of parameters: ', params))

print("Student1:")
macs, params = get_model_complexity_info(student1, (3, args.input_size, args.input_size), as_strings=True,
                                        print_per_layer_stat=False, verbose=False)
print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
print('{:<30}  {:<8}'.format('Number of parameters: ', params))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.device_count() > 1:
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    student = nn.DataParallel(student)
    student1 = nn.DataParallel(student1)
    if args.mode == "kd":
        teacher = nn.DataParallel(teacher)

student.to(device)
student1.to(device)

if args.mode == "kd":
    teacher.to(device)
else: 
    teacher = None

if args.mode == "kd":
    params_group = [
        {"params": list(filter(lambda p: p.requires_grad, teacher.parameters())), "lr" : args.learning_rate },
        {"params": list(filter(lambda p: p.requires_grad, student.parameters())), "lr" : args.learning_rate*10 },
    ]
else : 
    params_group = [
        {"params": list(filter(lambda p: p.requires_grad, student.parameters())), "lr" : args.learning_rate*10 },
    ]


if args.mode == "kd":
    params_group1 = [
        #{"params": list(filter(lambda p: p.requires_grad, teacher.parameters())), "lr" : args.learning_rate },
        {"params": list(filter(lambda p: p.requires_grad, student1.parameters())), "lr" : args.learning_rate*10 },
    ]
else : 
    params_group1 = [
        {"params": list(filter(lambda p: p.requires_grad, student1.parameters())), "lr" : args.learning_rate*10 },
    ]



#optimizer=torch.optim.AdamW(params_group,weight_decay=0.1)
#scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.no_epochs))

optimizer = torch.optim.Adam(params_group)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.no_epochs))

optimizer1 = torch.optim.Adam(params_group1)
scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, float(args.no_epochs))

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

def train(student,student1, optimizer,optimizer1, loader, epoch, device, args, teacher):
    student.train()
    student1.train()
    if args.mode == "kd":
        teacher.train()
    tic = time.time()
    
    total_loss = 0.0
    cur_loss = 0.0
    alpha=0.5
    alpha1=args.alpha1
    temp=1

    hard_loss=0
    soft_loss=0
    optimizer.zero_grad()
    optimizer1.zero_grad()

    for idx, (img, gt, fixations) in enumerate(loader):
        img = img.to(device)
        gt = gt.to(device)
        fixations = fixations.to(device)

        if not args.accum_fix:
            optimizer.zero_grad()

        if args.mode == "kd":
            with torch.cuda.amp.autocast(dtype=AMP_DT):
                pred_map = teacher(img)
                if args.amp == 'bf16':
                    pred_map = pred_map.float()
                loss = loss_func(pred_map, gt, fixations, args)

        with torch.cuda.amp.autocast(dtype=AMP_DT):
            pred_map_student = student(img)
            if args.amp == 'bf16':
                pred_map_student = pred_map_student.float()
            if args.mode == "kd":
                loss_s = loss_func(pred_map_student, pred_map.detach(), fixations, args)
                final_loss = ((1-alpha)*loss) + (alpha*loss_s)
            else :
                loss_s = loss_func(pred_map_student, gt, fixations, args)

        if args.mode == "kd":
            #scaler.scale((loss + loss_s)/args.batch_size_mul).backward()
            scaler.scale((final_loss)/args.batch_size_mul).backward()
        else:
            
            scaler.scale(loss_s/args.batch_size_mul).backward()

        if args.mode == "kd":
            #total_loss += loss.item() + loss_s.item()
            total_loss += final_loss.item()
            #cur_loss += loss.item() + loss_s.item()
            cur_loss += final_loss.item()
        else: 
            total_loss += loss_s.item()
            cur_loss += loss_s.item()
        
        if (idx + 1 if args.accum_fix else idx) % args.batch_size_mul == 0:
            scaler.step(optimizer)
            scaler.update()
            if args.accum_fix:
                optimizer.zero_grad()
        
        if not args.accum_fix:
            optimizer1.zero_grad()
        
        if args.mode == "kd":
            with torch.cuda.amp.autocast(dtype=AMP_DT):
                with torch.no_grad():
                    pred_s = student(img)
                    if args.amp == 'bf16':
                        pred_s = pred_s.float()
        
        with torch.cuda.amp.autocast(dtype=AMP_DT):
            pred_s1 = student1(img)
            if args.amp == 'bf16':
                pred_s1 = pred_s1.float()
            if args.mode == "kd":

                loss_1=loss_func(pred_s1, gt, fixations, args)  # use sigmoid here 
                loss_2=kldiv(pred_s1 / temp, pred_s.detach() / temp)
                final_loss=((1-alpha1) * loss_1) + ((alpha1*temp*temp) * loss_2)
            
            else :
                loss_s = loss_func(pred_s1, gt, fixations, args)

        if args.mode == "kd":
            #scaler.scale(loss + loss_s).backward()
            scaler1.scale((final_loss)/args.batch_size_mul).backward()
        
        else:
            #scaler.scale(loss_s).backward()
            scaler1.scale(loss_s/args.batch_size_mul).backward()

        if args.mode == "kd":
            total_loss += final_loss.item()
            hard_loss+=loss_1.item()
            soft_loss+=loss_2.item()
            cur_loss += final_loss.item()
        else: 
            total_loss += loss_s.item()
            cur_loss += loss_s.item()
        
        if (idx + 1 if args.accum_fix else idx) % args.batch_size_mul == 0:
            scaler1.step(optimizer1)
            scaler1.update()
            if args.accum_fix:
                optimizer1.zero_grad()


        if idx%args.log_interval==(args.log_interval-1):
            print('[{:2d}, {:5d}] avg_loss : {:.5f}, time:{:3f} minutes'.format(epoch, idx, cur_loss/args.log_interval, (time.time()-tic)/60))
            cur_loss = 0.0
            sys.stdout.flush()
    
    #print('[{:2d}, train] avg_loss : {:.5f}'.format(epoch, total_loss/len(loader)))
    print('[{:2d}, train] avg_loss : {:.5f} hard_loss : {:.5f} soft_loss : {:.5f}'.format(epoch, total_loss/len(loader),hard_loss/len(loader),soft_loss/len(loader)))

    sys.stdout.flush()

    return total_loss/len(loader)

def save_state_dict(student,student1,teacher, args):
    if torch.cuda.device_count() > 1: 
        if args.mode == "kd":
            params = {
                'student': student.module.state_dict(),
                'student1': student1.module.state_dict(),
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
                'student1': student1.state_dict(),
                'teacher': teacher.state_dict()
            }
        else :
            params = {
                'student': student.state_dict(),
            }
    torch.save(params, args.model_val_path)

if args.amp == 'bf16':  # torch 2.0.1 has no CUDA bf16 bilinear upsample: run it in float32 (as main.py)
    import torch.nn.functional as _F
    _interp = _F.interpolate
    def _interp_bf16(x, *a, **k):
        return _interp(x.float(), *a, **k).to(x.dtype) if x.dtype == torch.bfloat16 else _interp(x, *a, **k)
    _F.interpolate = _interp_bf16
scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == 'fp16'))
# with accum_fix, student1 gets its own scaler: a scale update after the first optimizer step would otherwise
# rescale only part of the student1 gradients accumulated since its last step
scaler1 = torch.cuda.amp.GradScaler(enabled=(args.amp == 'fp16')) if args.accum_fix else scaler

for epoch in range(0, args.no_epochs):
    loss = train(student,student1,optimizer,optimizer1,train_loader, epoch, device, args, teacher)

    if args.lr_sched:
        scheduler.step()
        scheduler1.step()

    with torch.no_grad():
        if args.mode == "kd":
            _ = validate(teacher, val_loader, epoch, device)
            _ = validate(student, val_loader, epoch, device)
            cc_loss = validate(student1, val_loader, epoch, device)
        else :
            cc_loss = validate(student, val_loader, epoch, device)

        if epoch == 0 :
            best_loss = cc_loss
        if best_loss <= cc_loss:
            best_loss = cc_loss
            print('[{:2d},  save, {}]'.format(epoch, args.model_val_path))
            save_state_dict(student,student1,teacher,args)
        print()
