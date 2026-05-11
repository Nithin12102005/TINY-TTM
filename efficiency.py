import torch
import torch.nn as nn
import time
import os
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error

from data.dataset import TimeSeriesDataset
from models.ttm_model import TinyTTM


# ===============================
# Utility Functions
# ===============================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_in_mb(model, path="temp.pth"):
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / (1024 * 1024)
    os.remove(path)
    return size


def evaluate_mse(model, loader, device):
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            output = model(xb)

            preds.append(output.cpu())
            trues.append(yb.cpu())

    preds = torch.cat(preds, dim=0)
    trues = torch.cat(trues, dim=0)

    # 🔥 FLATTEN TO 2D
    preds = preds.reshape(preds.size(0), -1)
    trues = trues.reshape(trues.size(0), -1)

    return mean_squared_error(trues.numpy(), preds.numpy())


# ===============================
# Main Efficiency Evaluation
# ===============================

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_path = "PharmaDrugSales.csv"
    seq_len = 96
    forecast_len = 24
    batch_size = 32
    epochs = 5   # For efficiency measurement

    # Load dataset
    train_data = TimeSeriesDataset(
        file_path,
        seq_len=seq_len,
        forecast_len=forecast_len,
        split='train'
    )

    test_data = TimeSeriesDataset(
        file_path,
        seq_len=seq_len,
        forecast_len=forecast_len,
        split='test'
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    num_channels = train_data.X.shape[1]

    # Initialize model
    model = TinyTTM(
        num_channels=num_channels,
        seq_len=seq_len,
        forecast_len=forecast_len
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # ===============================
    # Parameter + Size
    # ===============================
    params = count_parameters(model)
    size = model_size_in_mb(model)

    print("\n===== TinyTTM Model Info =====")
    print("Trainable Parameters:", params)
    print("Model Size (MB):", round(size, 3))

    # ===============================
    # Training Efficiency
    # ===============================
    print("\n===== Training Efficiency =====")

    total_start = time.time()

    for epoch in range(epochs):

        model.train()
        epoch_loss = 0
        epoch_start = time.time()

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / len(train_loader)

        print(f"Epoch {epoch+1}/{epochs}")
        print("  Avg Training MSE:", round(avg_loss, 6))
        print("  Time per Epoch (sec):", round(epoch_time, 3))

    total_training_time = time.time() - total_start

    # ===============================
    # Inference Efficiency
    # ===============================
    print("\n===== Inference Efficiency =====")

    model.eval()
    start_inf = time.time()

    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            _ = model(xb)

    inference_time = time.time() - start_inf

    # Throughput
    samples = len(test_loader.dataset)
    throughput = samples / inference_time

    # Test MSE
    test_mse = evaluate_mse(model, test_loader, device)

    print("Total Training Time (sec):", round(total_training_time, 3))
    print("Inference Time (sec):", round(inference_time, 3))
    print("Throughput (samples/sec):", round(throughput, 2))
    print("Test MSE:", round(test_mse, 6))


if __name__ == "__main__":
    main()