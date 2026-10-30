###################################################################################

########  Dataset : MIT1003


python main.py --mode NoKD --batch_size 16 --dataset mit1003 --student eeeac2_mlp --model_salicon_path vKD_efb4_mlp_eeeac2_mlp.pt --model_val_path Arch_mit1003_NoKD-model_eeeac2_mlp.pt  >> NOKD_Arch_mit1003_KD_Rd2_eeeac2.txt

##Self-PKD
python main.py --batch_size 16 --dataset mit1003 --teacher efb4 --student efb4_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path Arch_mit1003_model_self-PKD_efb4_mlp.pt

## Distill 1&2
python vKD2.py --dataset mit1003 --batch_size 16 --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Arch_mit1003_model_self-PKD_efb4_mlp.pt --model_salicon_path_student Arch_mit1003_NoKD-model_eeeac2_mlp.pt --model_val_path Arch_mit1003_eeeac2_KDrd2.pt >> Arch_mit1003_KD_Rd2_eeeac2.txt

########  Dataset : CAT2000


python main.py --mode NoKD --batch_size 16 --dataset cat2000 --student eeeac2_mlp --model_salicon_path vKD_efb4_mlp_eeeac2_mlp.pt --model_val_path Arch_cat2000_NoKD-model_eeeac2_mlp.pt >> NOKD_Arch_cat2000_KD_Rd2_eeeac2.txt

##Self-PKD
python main.py --batch_size 16 --dataset cat2000 --teacher efb4 --student efb4_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path Arch_cat2000_model_self-PKD_efb4_mlp.pt

## Distill 1&2
python vKD2.py --dataset cat2000 --batch_size 16 --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Arch_cat2000_model_self-PKD_efb4_mlp.pt --model_salicon_path_student Arch_cat2000_NoKD-model_eeeac2_mlp.pt --model_val_path Arch_cat2000_eeeac2_KDrd2.pt >> Arch_cat2000_KD_Rd2_eeeac2.txt

########  Dataset : OSIE

python main.py --mode NoKD --batch_size 16 --dataset osie --student eeeac2_mlp --model_salicon_path vKD_efb4_mlp_eeeac2_mlp.pt --model_val_path Arch_osie_NoKD-model_eeeac2_mlp.pt >> NOKD_Arch_osie_KD_Rd2_eeeac2.txt

##Self-PKD
python main.py --batch_size 16 --dataset osie --teacher efb4 --student efb4_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path Arch_osie_model_self-PKD_efb4_mlp.pt

## Distill 1&2
python vKD2.py --dataset osie --batch_size 16 --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Arch_osie_model_self-PKD_efb4_mlp.pt --model_salicon_path_student Arch_osie_NoKD-model_eeeac2_mlp.pt --model_val_path Arch_osie_eeeac2_KDrd2.pt >> Arch_osie_KD_Rd2_eeeac2.txt


########  Dataset : PASCAL-S

python main.py --mode NoKD --batch_size 16 --dataset pascals --student eeeac2_mlp --model_salicon_path vKD_efb4_mlp_eeeac2_mlp.pt --model_val_path Arch_pascals_NoKD-model_eeeac2_mlp.pt >> NOKD_Arch_pascals_KD_Rd2_eeeac2.txt

##Self-PKD
python main.py --batch_size 16 --dataset pascals --teacher efb4 --student efb4_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path Arch_pascals_model_self-PKD_efb4_mlp.pt

## Distill 1&2
python vKD2.py --dataset pascals --batch_size 16 --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Arch_pascals_model_self-PKD_efb4_mlp.pt --model_salicon_path_student Arch_pascals_NoKD-model_eeeac2_mlp.pt --model_val_path Arch_pascals_eeeac2_KDrd2.pt >> Arch_pascals_KD_Rd2_eeeac2.txt


########  Dataset : dutomron


python main.py --mode NoKD --batch_size 16  --dataset dutomron --student eeeac2_mlp --model_salicon_path vKD_efb4_mlp_eeeac2_mlp.pt --model_val_path Arch_dutomron_NoKD-model_eeeac2_mlp.pt >> NOKD_Arch_dutomron_KD_Rd2_eeeac2.txt

##Self-PKD
python main.py --batch_size 16 --dataset dutomron --teacher efb4 --student efb4_mlp --model_salicon_path Self_efb4_efb4_mlp.pt --model_val_path Arch_dutomron_model_self-PKD_efb4_mlp.pt

## Distill 1&2
python vKD2.py --dataset dutomron --batch_size 16 --teacher efb4_mlp --student eeeac2_mlp --model_salicon_path Arch_dutomron_model_self-PKD_efb4_mlp.pt --model_salicon_path_student Arch_dutomron_NoKD-model_eeeac2_mlp.pt --model_val_path Arch_dutomron_eeeac2_KDrd2.pt >> Arch_dutomron_KD_Rd2_eeeac2.txt
















