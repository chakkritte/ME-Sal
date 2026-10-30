#!/bin/bash
# python main.py --student eeeac2_mlp --no_epochs 25 --mode nokd >>  eeeac2_mlp.txt
python main.py --student ghostnet_mlp --no_epochs 25 --mode nokd >>  ghostnet_mlp.txt
# python main.py --student ofa595_mlp --no_epochs 25 --mode nokd >>  ofa595_mlp.txt
# sleep 40s
# python main.py --student efb4_mlp --no_epochs 25 --mode nokd --batch_size 32 --batch_size_mul 2 >>  efb4_mlp.txt
# python main.py --student mbv3_mlp --no_epochs 25 --mode nokd >>  mbv3_mlp.txt
# sleep 50s
# python main.py --student eeeac2 --no_epochs 25 --mode nokd >>  eeeac2_cnn.txt
python main.py --student ghostnet --no_epochs 25 --mode nokd >>  ghostnet_cnn.txt
# python main.py --student ofa595 --no_epochs 25 --mode nokd >>  ofa595_cnn.txt
python main.py --student efb4 --no_epochs 25 --mode nokd --batch_size 32 --batch_size_mul 2 >>  efb4_cnn.txt
python main.py --student mbv3 --no_epochs 25 --mode nokd --learning_rate 0.00001 >>  mbv3_cnn.txt   


#python main.py --student mbv3 --no_epochs 10 --mode nokd  --batch_size_mul 2 --batch_size 32 >> 
#python main.py --student eeeac2_tran --no_epochs 25 --mode nokd --batch_size_mul 2 --batch_size 32 >>  eeeac2_tran.txt

python main.py --student efb4_mlp_tran --no_epochs 25 --mode nokd --batch_size_mul 2 --batch_size 32 >>  efb4_tran.txt

# python main.py --student mbv3_tran --no_epochs 25 --mode nokd --batch_size 32 --batch_size_mul 2 >>  mbv3_tran.txt

python main.py --student ofa595_tran --no_epochs 25 --mode nokd --batch_size 16 --batch_size_mul 4 >>  ofa595_tran.txt
python main.py --student ghostnet_tran --no_epochs 25 --mode nokd --batch_size 32 --batch_size_mul 2 >>  ghostnet_tran.txt