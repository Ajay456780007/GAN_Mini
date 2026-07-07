import numpy as np
import pandas as pd


# Function used for loading the features and frames
def Load_data(DB):
    all_frames = np.load(f"../data_loader/{DB}/Complete_frames.npy")
    Resnet_features = np.load(f"../data_loader/{DB}/Resnet_Features.npy")
    return all_frames, Resnet_features


# Function used for splitting the data
def Split_data(DB, num):
    all_frames, Resnet_features = Load_data(DB)

    total_samples = len(all_frames)

    indices = np.random.choice(total_samples, size=num, replace=False)

    selected_frames = all_frames[indices]
    selected_features = Resnet_features[indices]

    return selected_frames, selected_features
