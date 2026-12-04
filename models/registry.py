"""Short model names used by the evaluation scripts -> class names in models/backbone.py."""
MODELS = {
    'eeeac2': 'EEEAC2_CNN', 'eeeac2_cnn3': 'EEEAC2_CNN3', 'eeeac2_cnn3dw': 'EEEAC2_CNN3DW', 'eeeac2_cnn3lr': 'EEEAC2_CNN3LR', 'eeeac2_mlpdw': 'EEEAC2_MLPDW', 'eeeac2_mlp': 'EEEAC2_MLP', 'eeeac2_tran': 'EEEAC2_Tran',
    'efb0': 'EfficientNet_cnn', 'efb0_mlp': 'EfficientNet_mlp',
    'efb4': 'EfficientNetB4_cnn', 'efb4_mlp': 'EfficientNetB4_mlp', 'efb4_tran': 'EfficientNetB4_Tran',
    'efb4ns': 'EfficientNetB4NS_cnn', 'efb4ns_mlp': 'EfficientNetB4NS_mlp',
    'dinov2b_mlp': 'DINOv2_B_MLP', 'dinov2l_mlp': 'DINOv2_L_MLP',
    'evitb1': 'EfficientViT_B1_CNN',
    'iformers': 'IFormerS_CNN', 'iformers_mlp': 'IFormerS_MLP', 'mambaoutf': 'MambaOutFemto_CNN', 'mambaoutf_mlp': 'MambaOutFemto_MLP',
    'mbv4m': 'MobileNetV4M_CNN', 'mbv4m_mlp': 'MobileNetV4M_MLP', 'starnets2': 'StarNetS2_CNN', 'starnets2_mlp': 'StarNetS2_MLP', 'evitb1_mlp': 'EfficientViT_B1_MLP',
    'ghostnet': 'GhostNet_CNN', 'ghostnet_mlp': 'GhostNet_MLP', 'ghostnet_tran': 'GhostNet_Tran',
    'mbv3': 'MobileNetV3_CNN', 'mbv3_mlp': 'MobileNetV3_MLP', 'mbv3_tran': 'MobileNetV3_Tran',
    'ofa595': 'OFA595_CNN', 'ofa595_mlp': 'OFA595_MLP', 'ofa595_tran': 'OFA595_Tran',
}

# R18: generic timm backbones (models.backbone.TIMM_AUTO): 'ta_<key>' -> TA_<key>_CNN, 'ta_<key>_mlp' -> TA_<key>_MLP
from models.backbone import TIMM_AUTO as _TA
for _k in _TA:
    MODELS['ta_' + _k] = 'TA_%s_CNN' % _k
    MODELS['ta_' + _k + '_mlp'] = 'TA_%s_MLP' % _k
