#!/bin/bash
python onestage.py --teacher efb4 --student efb4_mlp --student1 eeeac2_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path 1ST_B4_B4_mlp_C2_mlp1.pt >> 1stageEFB4_EFB4_mlp_EEEC2_mlp.txt
sleep 30
python onestage.py --teacher ofa595 --student ofa595_mlp --student1 eeeac2_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path 1ST_95_95_mlp_C2_mlp1.pt >> 1ST_95_95_mlp_C2_mlp.txt
python onestage.py --teacher efb4 --student efb4_mlp --student1 mbv3_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path 1ST_B4_B4_mlp_mbv3_mlp1.pt >> 1stageEFB4_EFB4_mlp_mbv3_mlp.txt
sleep 30
python onestage.py --teacher ofa595 --student ofa595_mlp --student1 mbv3_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path 1ST_95_95_mlp_mbv3_mlp1.pt >> 1ST_95_95_mlp_mbv3_mlp.txt
python onestage.py --teacher efb4 --student efb4_mlp --student1 ghostnet_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path 1ST_B4_B4_mlp_GNet_mlp1.pt >> 1stageEFB4_EFB4_mlp_GNet_mlp.txt
sleep 30
python onestage.py --teacher ofa595 --student ofa595_mlp --student1 ghostnet_mlp --no_epochs 25 --batch_size 16 --batch_size_mul 4 --model_val_path 1ST_95_95_mlp_GNet_mlp1.pt >> 1ST_95_95_mlp_GNet_mlp.txt