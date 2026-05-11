import torch
import torch.nn as nn
import time
import pandas as pd
from torch.utils.data import DataLoader
from data.dataset import TimeSeriesDataset
from models.ttm_model import TinyTTM


# ----------------------------
# Basic LSTM Model
# ----------------------------
class LSTMModel(nn.Module):
    def __init__(self, num_channels, hidden_size=64, forecast_len=24):
        super().__init__()
        self.lstm = nn.LSTM(input_size=num_channels,
                            hidden_size=hidden_size,
                            batch_first=True)
        self.fc = nn.Linear(hidden_size, forecast_len * num_channels)
        self.forecast_len = forecast_len
        self.num_channels = num_channels

    def forward(self, x):
        x = x.permute(0, 2, 1)  # [B,T,C]
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        out = out.view(x.size(0), self.num_channels, self.forecast_len)
        return out


# ----------------------------
# Basic GRU Model
# ----------------------------
class GRUModel(nn.Module):
    def __init__(self, num_channels, hidden_size=64, forecast_len=24):
        super().__init__()
        self.gru = nn.GRU(input_size=num_channels,
                          hidden_size=hidden_size,
                          batch_first=True)
        self.fc = nn.Linear(hidden_size, forecast_len * num_channels)
        self.forecast_len = forecast_len
        self.num_channels = num_channels

    def forward(self, x):
        x = x.permute(0, 2, 1)
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.fc(out)
        out = out.view(x.size(0), self.num_channels, self.forecast_len)
        return out


# ----------------------------
# Simple Transformer Model
# ----------------------------
class SimpleTransformer(nn.Module):
    def __init__(self, num_channels, seq_len=96, forecast_len=24, d_model=64):
        super().__init__()
        self.embedding = nn.Linear(num_channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=4,
                                                   batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                 num_layers=2)
        self.fc = nn.Linear(d_model, forecast_len * num_channels)
        self.forecast_len = forecast_len
        self.num_channels = num_channels

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.embedding(x)
        x = self.transformer(x)
        x = x[:, -1, :]
        x = self.fc(x)
        x = x.view(x.size(0), self.num_channels, self.forecast_len)
        return x


# ----------------------------
# Utility Functions
# ----------------------------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, loader, device):
    model.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    total_loss = 0
    start_time = time.time()

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    epoch_time = time.time() - start_time
    return total_loss / len(loader), epoch_time


# ----------------------------
# Main Comparison
# ----------------------------

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_path = "PharmaDrugSales.csv"
    seq_len = 96
    forecast_len = 24

    train_data = TimeSeriesDataset(file_path,
                                   seq_len=seq_len,
                                   forecast_len=forecast_len,
                                   split='train')

    loader = DataLoader(train_data, batch_size=32, shuffle=True)

    num_channels = train_data.X.shape[1]

    models = {
        "TinyTTM": TinyTTM(num_channels, seq_len, forecast_len),
        "LSTM": LSTMModel(num_channels, forecast_len=forecast_len),
        "GRU": GRUModel(num_channels, forecast_len=forecast_len),
        "Transformer": SimpleTransformer(num_channels, seq_len, forecast_len)
    }

    results = []

    for name, model in models.items():

        model = model.to(device)

        params = count_parameters(model)

        loss, epoch_time = train_one_epoch(model, loader, device)

        results.append({
            "Model": name,
            "Parameters": params,
            "Train MSE (1 Epoch)": loss,
            "Time per Epoch (sec)": epoch_time
        })

        print(f"{name} Done.")

    results_df = pd.DataFrame(results)
    print("\nModel Efficiency Comparison:\n")
    print(results_df)


if __name__ == "__main__":
    main()