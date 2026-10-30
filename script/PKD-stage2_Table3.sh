#!/bin/bash
# PKD2- Teacher :efb4_mlp
python main.py --teacher efb4_mlp --student eeeac2_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_efb4_mlp_eeeac2_mlp.pt >> PKDS2_efb4_mlp_eeeac2_mlp.txt
python main.py --teacher efb4_mlp --student ghostnet_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_efb4_mlp_ghostnet_mlp.pt >> PKDS2_efb4_mlp_ghostnet_mlp.txt
python main.py --teacher efb4_mlp --student mbv3_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_efb4_mlp_mbv3_mlp.pt >> PKDS2_efb4_mlp_mbv3_mlp.txt

# PKD2- Teacher :ofa595_mlp
python main.py --teacher ofa595_mlp --student eeeac2_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_ofa595_mlp_eeeac2_mlp.pt >> PKDS2_ofa595_mlp_eeeac2_mlp.txt
python main.py --teacher ofa595_mlp --student ghostnet_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_ofa595_mlp_ghostnet_mlp.pt >> PKDS2_ofa595_mlp_ghostnet_mlp.txt
python main.py --teacher ofa595_mlp --student mbv3_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_ofa595_mlp_mbv3_mlp.pt >> PKDS2_ofa595_mlp_mbv3_mlp.txt

## efb0_mlp as student
python main.py --teacher ofa595_mlp --student efb0_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_ofa595_mlp_efb0_mlp.pt >> PKDS2_ofa595_mlp_efb0_mlp.txt
python main.py --teacher efb4_mlp --student efb0_mlp --no_epochs 25 --batch_size 32 --batch_size_mul 2 --model_val_path PKDS2_efb4_mlp_efb0_mlp.pt >> PKDS2_efb4_mlp_efb0_mlp.txt
