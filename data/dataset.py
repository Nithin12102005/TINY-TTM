import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np


class TimeSeriesDataset(Dataset):

    def __init__(self, file_path, seq_len=96, forecast_len=24,
                 split='train', train_ratio=0.7, val_ratio=0.1):

        df = pd.read_csv(file_path)

        df = df.iloc[:, 1:]
        df = df.select_dtypes(include=['int64', 'float64'])

        data = df.values.astype('float32')

        print("Total rows after cleaning:", len(data))

        total = len(data)
        train_end = int(total * train_ratio)
        val_end = int(total * (train_ratio + val_ratio))

        if split == 'train':
            data = data[:train_end]
        elif split == 'val':
            data = data[train_end:val_end]
        else:
            data = data[val_end:]

        self.X, self.Y = [], []

        for i in range(len(data) - seq_len - forecast_len):
            self.X.append(data[i:i+seq_len])
            self.Y.append(data[i+seq_len:i+seq_len+forecast_len])

        print("Samples created:", len(self.X))

        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.Y = torch.tensor(np.array(self.Y), dtype=torch.float32)

        self.X = self.X.permute(0,2,1)
        self.Y = self.Y.permute(0,2,1)


    def __len__(self):
        return len(self.X)


    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]