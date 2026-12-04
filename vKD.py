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
parser.add_argument('--amp', default='fp16', choices=['fp16', 'bf16'],
                    help='autocast precision: fp16 (default, with GradScaler) or bf16 (no scaler; implies --fp32_loss 1)')
parser.add_argument('--alpha',default=0.9, type=float, help='weight of the soft (teacher) loss; KD.py fixes 0.8')
parser.add_argument('--nss_sig_coeff', default=0.0, type=float,
                    help='weight of the fixation term 1 - sigmoid(NSS) of Semi-PKD, added to the total loss outside the alpha mix; '
                         '0 (default) = off. (The legacy --nss flag adds +NSS and would lower NSS; do not use it.)')
parser.add_argument('--teacher_ckpts', default='', type=str,
                    help='comma-separated Stage 1 checkpoints (key student); if set, the teacher is the mean of their maps '
                         '(training-time teacher only) and --model_salicon_path is ignored')
parser.add_argument('--input_hw', nargs=2, type=int, default=[384, 384],
                    help='SALICON input height and width for training and validation (default 384 384 = paper)')

parser.add_argument('--loss_mode', default='legacy', choices=['legacy', 'balanced'],
                    help="legacy (default) = (1-alpha)*loss_func(GT) + alpha*KLD(teacher); balanced = R16 loss_r16.balanced "
                         "(gt_w*D(P,G) + t_w*D(P,T) + nss_sig_coeff*(1-sigmoid(NSS)), float32; --alpha unused)")
parser.add_argument('--gt_w', default=1.0, type=float, help='balanced mode: weight of D(P, GT)')
parser.add_argument('--t_w', default=1.0, type=float, help='balanced mode: weight of D(P, teacher)')
parser.add_argument('--fp32_loss', default=0, type=int, help='1 = legacy losses in float32 outside autocast')
parser.add_argument('--grad_clip', default=0.0, type=float, help='> 0: clip the gradient norm (after unscaling); 0 = off')
parser.add_argument('--holdout_ids', default='', type=str,
                    help='file of SALICON train ids: train without them and validate/select on them (val split unused)')
args = parser.parse_args()
AMP_DT = torch.bfloat16 if args.amp == 'bf16' else torch.float16
if args.amp == 'bf16':  # the loss (auc_judd) goes through numpy, which has no bfloat16
    args.fp32_loss = 1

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

_EFB4NS = {'efb4ns': 'EfficientNetB4NS_cnn', 'efb4ns_mlp': 'EfficientNetB4NS_mlp'}  # R18 Addendum D
if args.student in _EFB4NS:
    student = globals()[_EFB4NS[args.student]](num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
if args.teacher in _EFB4NS:
    teacher = globals()[_EFB4NS[args.teacher]](num_channels=3, train_enc=True, load_weight=1, output_size=args.output_size, readout=args.readout)
def _timm_auto(name):  # R18: 'ta_<key>' (CNN decoder) or 'ta_<key>_mlp' (MLP decoder), keys in models.backbone.TIMM_AUTO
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
    train_dataset = data.SaliconDataset(args.dataset_dir, train=True, input_size_h=args.input_hw[0], input_size_w=args.input_hw[1])
    val_dataset = data.SaliconDataset(args.dataset_dir, train=False, input_size_h=args.input_hw[0], input_size_w=args.input_hw[1])
    if args.holdout_ids:
        import loss_r16
        train_dataset, val_dataset = loss_r16.apply_holdout(data, train_dataset, args.dataset_dir, args.input_hw, args.holdout_ids)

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

# if args.dataset != "salicon":
#      model_load_state_dict(student , teacher, args.model_salicon_path)

#if using pre-trained ImageNet disable below line
class MeanTeacher(nn.Module):
    """Fixed training-time teacher: mean of the saliency maps of several Stage 1 networks."""
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)
    def forward(self, x):
        return torch.stack([n(x) for n in self.nets], 0).mean(0)

if args.teacher_ckpts:
    import copy
    nets = []
    for c in args.teacher_ckpts.split(','):
        t = copy.deepcopy(teacher)
        t.load_state_dict(torch.load(c, map_location='cpu')["student"], strict=True)
        nets.append(t)
    teacher = MeanTeacher(nets)
    print("teacher = mean of", len(nets), "Stage 1 networks:", args.teacher_ckpts)
else:
    teacher.load_state_dict(torch.load(args.model_salicon_path)["student"], strict=True)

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

optimizer = torch.optim.Adam(params_group)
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
    alpha=args.alpha

    for idx, (img, gt, fixations) in enumerate(loader):
        img = img.to(device)
        gt = gt.to(device)
        fixations = fixations.to(device)

        optimizer.zero_grad()


        if args.mode == "kd":
            with torch.cuda.amp.autocast(dtype=AMP_DT):
                with torch.no_grad():
                    pred_map = teacher(img)
                #loss = loss_func(pred_map, gt, fixations, args)
        
        with torch.cuda.amp.autocast(dtype=AMP_DT):
            pred_map_student = student(img)
        if args.mode == "kd" and args.loss_mode == 'balanced':
            import loss_r16
            final_loss, loss_1, loss_2 = loss_r16.balanced(pred_map_student, gt, pred_map, fixations,
                                                           args.gt_w, args.t_w, args.nss_sig_coeff)
        with torch.cuda.amp.autocast(enabled=not args.fp32_loss):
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
                if args.nss_sig_coeff > 0:
                    final_loss = final_loss + args.nss_sig_coeff * (1 - torch.sigmoid(nss(pred_map_student.float(), fixations.float())))
            

                # final_loss = ((1-alpha)*(loss_func(pred_map_student, gt, fixations, args)) 
                #              + ((alpha*temp*temp)*(MSE(pred_map_student / temp, pred_map.detach() / temp))))
                
                # final_loss = ((1-alpha)*(MSE(pred_map_student, gt)) 
                #              + ((alpha*temp*temp)*(KLD(F.log_softmax(pred_map_student / temp), F.softmax(pred_map.detach() / temp)))))
                
                # final_loss = ((1-alpha)*(loss_func(pred_map_student, gt, fixations, args)) 
                #               + ((alpha*temp*temp)*(KLD(torch.log(pred_map_student) / temp, pred_map.detach() / temp))))

            else :
                loss_s = loss_func(pred_map_student, gt, fixations, args)
                if args.nss_sig_coeff > 0:
                    loss_s = loss_s + args.nss_sig_coeff * (1 - torch.sigmoid(nss(pred_map_student.float(), fixations.float())))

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
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()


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

if args.amp == 'bf16':  # torch 2.0.1 has no CUDA bf16 bilinear upsample: run it in float32 (as main.py);
    # patched here, after the ptflops count, which keys on the original F.interpolate
    import torch.nn.functional as _F
    _interp = _F.interpolate
    def _interp_bf16(x, *a, **k):
        return _interp(x.float(), *a, **k).to(x.dtype) if x.dtype == torch.bfloat16 else _interp(x, *a, **k)
    _F.interpolate = _interp_bf16
scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == 'fp16'))

# with torch.no_grad():
#     _ = validate(teacher, val_loader, 0, device)

for epoch in range(0, args.no_epochs):
    loss = train(student, optimizer , train_loader, epoch, device, args, teacher)

    if args.lr_sched:
        scheduler.step()

    with torch.no_grad():
        if args.mode == "kd":
            _ = validate(teacher, val_loader, epoch, device)
            cc_loss = validate(student, val_loader, epoch, device)
        else :
            cc_loss = validate(student, val_loader, epoch, device)

        if epoch == 0 :
            best_loss = cc_loss
        if best_loss <= cc_loss:
            best_loss = cc_loss
            print('[{:2d},  save, {}]'.format(epoch, args.model_val_path))
            save_state_dict(student , teacher, args)
        print()
