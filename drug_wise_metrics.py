import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from models.ttm_model import TinyTTM
from data.dataset import TimeSeriesDataset


# ----------------------------
# Settings
# ----------------------------
file_path = "PharmaDrugSales.csv"
seq_len = 96
forecast_len = 24
batch_size = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# Load Test Dataset
# ----------------------------
test_data = TimeSeriesDataset(
    file_path,
    seq_len=seq_len,
    forecast_len=forecast_len,
    split='test'
)

test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

num_channels = test_data.X.shape[1]


# ----------------------------
# Load Trained Model
# ----------------------------
model = TinyTTM(
    num_channels=num_channels,
    seq_len=seq_len,
    forecast_len=forecast_len
)

model.load_state_dict(torch.load("ttm_model.pth"))
model.to(device)
model.eval()


# ----------------------------
# Initialize Metric Storage
# ----------------------------
all_predictions = []
all_targets = []


# ----------------------------
# Collect Predictions
# ----------------------------
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        yb = yb.to(device)

        pred = model(xb)

        all_predictions.append(pred.cpu().numpy())
        all_targets.append(yb.cpu().numpy())


all_predictions = np.concatenate(all_predictions, axis=0)
all_targets = np.concatenate(all_targets, axis=0)


# ----------------------------
# Compute Per-Drug Metrics
# ----------------------------

medicine_names = [
    'AceticAcidDerivatives',
    'PropionicAcidDerivatives',
    'SalicylicAcidDerivatives',
    'PyrazolonesAndAnilides',
    'AnxiolyticDrugs',
    'HypnoticsSndSedativesDrugs',
    'ObstructiveAirwayDrugs',
    'Antihistamines'
]

results = []

for i, name in enumerate(medicine_names):

    pred_drug = all_predictions[:, i, :]
    true_drug = all_targets[:, i, :]

    mse = np.mean((pred_drug - true_drug) ** 2)
    mae = np.mean(np.abs(pred_drug - true_drug))

    results.append({
        "Medicine": name,
        "MSE": mse,
        "MAE": mae
    })


results_df = pd.DataFrame(results)

print("\nPer-Drug Forecasting Performance:\n")
print(results_df.sort_values("MSE"))