import cv2
import numpy as np
import os
import csv
import torch
from loss import cc  # Import your custom cc function

saliency_folder = "/home/ayazumer/PKD_visualization/PKD/result/efb4_mlp_sal_val"
ground_truth_folder = "/home/ayazumer/dataset/data/salicon/saliency/val"
output_csv_file = "cc_scores_Efb4.csv"

saliency_files = os.listdir(saliency_folder)
ground_truth_files = os.listdir(ground_truth_folder)

cc_scores = []

with open(output_csv_file, mode='w', newline='') as csv_file:
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Saliency File ID", "Ground Truth File ID", "CC Score"])
    
    for saliency_file in saliency_files:
        saliency_path = os.path.join(saliency_folder, saliency_file)
        ground_truth_path = os.path.join(ground_truth_folder, saliency_file)  # Assuming filenames are the same
        
        if os.path.isfile(ground_truth_path):
            # Load saliency and ground truth maps
            saliency_map = cv2.imread(saliency_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)  # Convert to floating-point
            ground_truth_map = cv2.imread(ground_truth_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)  # Convert to floating-point

            # Ensure the shape is (1, w, h)
            saliency_map = saliency_map[None, ...]
            ground_truth_map = ground_truth_map[None, ...]

            # Convert to PyTorch tensors
            saliency_map = torch.from_numpy(saliency_map)
            ground_truth_map = torch.from_numpy(ground_truth_map)

            # Calculate the CC score using your custom cc function
            cc_score_value = cc(saliency_map, ground_truth_map)

            cc_scores.append(cc_score_value)
            
            # Write the results to the CSV file
            csv_writer.writerow([saliency_file, saliency_file, cc_score_value.item()])
            
            print(f"CC Score for {saliency_file} vs {saliency_file} (Ground Truth): {cc_score_value.item()}")
        else:
            print(f"Ground truth not found for {saliency_file}")