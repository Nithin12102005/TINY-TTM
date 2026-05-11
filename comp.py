import torch
import pandas as pd
from sklearn.metrics import mean_squared_error

from models.ttm_model import TinyTTM
from models.lstm_model import LSTMModel
from data.dataset import TimeSeriesDataset

from torch.utils.data import DataLoader


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_model(model, dataloader):
    model.eval()

    preds = []
    trues = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            output = model(x)

            preds.append(output.cpu())
            trues.append(y.cpu())

    preds = torch.cat(preds).numpy()
    trues = torch.cat(trues).numpy()

    mse = mean_squared_error(trues.flatten(), preds.flatten())

    return mse


def main():

    file_path = "PharmaDrugSales.csv"

    dataset = TimeSeriesDataset(file_path, seq_len=96, forecast_len=24)

    test_loader = DataLoader(dataset, batch_size=32)

    input_dim = dataset.num_features

    # TinyTTM Model
    ttm = TinyTTM(
        input_dim=input_dim,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        forecast_len=24
    ).to(device)

    ttm.load_state_dict(torch.load("ttm_model.pth"))

    # LSTM Model
    lstm = LSTMModel(
        input_dim=input_dim,
        hidden_dim=64,
        num_layers=2,
        forecast_len=24
    ).to(device)

    lstm.load_state_dict(torch.load("lstm_model.pth"))

    ttm_mse = evaluate_model(ttm, test_loader)
    lstm_mse = evaluate_model(lstm, test_loader)

    results = pd.DataFrame({
        "Model": ["TinyTTM", "LSTM"],
        "MSE": [ttm_mse, lstm_mse]
    })

    print("\nModel Performance Comparison\n")
    print(results)


if __name__ == "__main__":
    main()