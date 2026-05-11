import torch
from torch.utils.data import DataLoader

from data.dataset import TimeSeriesDataset
from models.ttm_model import TinyTTM
from training.train import train_model


def main():

    file_path = "PharmaDrugSales.csv"

    # Sequence settings (hourly data)
    seq_len = 96        # Past 4 days
    forecast_len = 24   # Predict next 24 hours

    # Create datasets
    train_data = TimeSeriesDataset(
        file_path,
        seq_len=seq_len,
        forecast_len=forecast_len,
        split='train'
    )

    val_data = TimeSeriesDataset(
        file_path,
        seq_len=seq_len,
        forecast_len=forecast_len,
        split='val'
    )

    test_data = TimeSeriesDataset(
        file_path,
        seq_len=seq_len,
        forecast_len=forecast_len,
        split='test'
    )

    print("Train samples:", len(train_data))
    print("Val samples:", len(val_data))
    print("Test samples:", len(test_data))

    # Get number of input features dynamically
    num_channels = train_data.X.shape[1]
    print("Number of input features:", num_channels)

    # Initialize model
    model = TinyTTM(
        num_channels=num_channels,
        seq_len=seq_len,
        forecast_len=forecast_len,
        patch_len=16,
        d_model=64,
        num_layers=4,
        hidden_dim=128
    )

    # Train model
    model = train_model(model, train_data, val_data)

    # Save model
    torch.save(model.state_dict(), "ttm_model.pth")
    print("Model saved successfully.")


if __name__ == "__main__":
    main()

    