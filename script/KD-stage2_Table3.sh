#!/bin/bash
# Teacher:Efb4_mlp
python vKD.py --teacher efb4_mlp --student eeeac2_mlp --no_epochs 25 --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path vKD_efb4_mlp_eeeac2_mlp.pt >> vKD_efb4_mlp_eeeac2_mlp.txt
python vKD.py --teacher efb4_mlp --student ghostnet_mlp --no_epochs 25 --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path vKD_efb4_mlp_ghostnet_mlp.pt >> vKD_efb4_mlp_ghostnet_mlp.txt
python vKD.py --teacher efb4_mlp --student mbv3_mlp --no_epochs 25 --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path vKD_efb4_mlp_mbv3_mlp.pt >> vKD_efb4_mlp_mbv3_mlp.txt

# Teacher:ofa595_mlp
python vKD.py --teacher ofa595_mlp --student eeeac2_mlp --no_epochs 25 --model_salicon_path Self_ofa595_ofa595_mlp.pt --model_val_path vKD_ofa595_mlp_eeeac2_mlp.pt >> vKD_ofa595_mlp_eeeac2_mlp.txt
python vKD.py --teacher ofa595_mlp --student ghostnet_mlp --no_epochs 25 --model_salicon_path Self_ofa595_ofa595_mlp.pt --model_val_path vKD_ofa595_mlp_ghostnet_mlp.pt >> vKD_ofa595_mlp_ghostnet_mlp.txt
python vKD.py --teacher ofa595_mlp --student mbv3_mlp --no_epochs 25 --model_salicon_path Self_ofa595_ofa595_mlp.pt --model_val_path vKD_ofa595_mlp_mbv3_mlp.pt >> vKD_ofa595_mlp_mbv3_mlp.txt

##student: efb0
# python vKD.py --teacher ofa595_mlp --student efb0_mlp --no_epochs 25 --model_salicon_path Self_ofa595_ofa595_mlp.pt --model_val_path vKD_ofa595_mlp_efb0_mlp.pt >> vKD_ofa595_mlp_efb0_64_mlp.txt
# python vKD.py --teacher ofa595_mlp --student efb0_mlp --no_epochs 25 --batch_size 32 --model_salicon_path Self_ofa595_ofa595_mlp.pt --model_val_path vKD_ofa595_mlp_efb0_mlp.pt >> vKD_ofa595_mlp_efb0_mlp_32.txt
# python vKD.py --teacher efb4_mlp --student efb0_mlp --no_epochs 25 --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path vKD_efb4_mlp_efb0_mlp.pt >> vKD_efb4_mlp_efb0_mlp_64.txt
# python vKD.py --teacher efb4_mlp --student efb0_mlp --batch_size 32 --no_epochs 25 --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path vKD_efb4_mlp_efb0_mlp.pt >> vKD_efb4_mlp_efb0_mlp_32.txt
