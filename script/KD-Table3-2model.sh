#!/bin/bash
# Teacher:Efb4_mlp
python KD.py --teacher efb4_mlp --student eeeac2_mlp --no_epochs 25 --model_salicon_path efb4_mlp_teacher.pt --model_val_path KD_efb4_mlp_eeeac2_mlp.pt >> KD_efb4_mlp_eeeac2_mlp.txt
python KD.py --teacher efb4_mlp --student ghostnet_mlp --no_epochs 25  --model_salicon_path efb4_mlp_teacher.pt --model_val_path KD_efb4_mlp_ghostnet_mlp.pt >> KD_efb4_mlp_ghostnet_mlp.txt
python KD.py --teacher efb4_mlp --student mbv3_mlp --no_epochs 25  --model_salicon_path efb4_mlp_teacher.pt --model_val_path KD_efb4_mlp_mbv3_mlp.pt >> KD_efb4_mlp_mbv3_mlp.txt

# Teacher:ofa595_mlp
python KD.py --teacher ofa595_mlp --student eeeac2_mlp --no_epochs 25 --model_salicon_path ofa595_mlp_teacher.pt --model_val_path KD_ofa595_mlp_eeeac2_mlp.pt >> KD_ofa595_mlp_eeeac2_mlp.txt
python KD.py --teacher ofa595_mlp --student ghostnet_mlp --no_epochs 25 --model_salicon_path ofa595_mlp_teacher.pt --model_val_path KD_ofa595_mlp_ghostnet_mlp.pt >> KD_ofa595_mlp_ghostnet_mlp.txt
python KD.py --teacher ofa595_mlp --student mbv3_mlp --no_epochs 25  --model_salicon_path ofa595_mlp_teacher.pt --model_val_path KD_ofa595_mlp_mbv3_mlp.pt >> KD_ofa595_mlp_mbv3_mlp.txt
