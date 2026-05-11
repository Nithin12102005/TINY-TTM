import torch
import numpy as np
import matplotlib.pyplot as plt
from data.dataset import TimeSeriesDataset
from models.ttm_model import TinyTTM

# ----------------------------
# Load dataset
# ----------------------------
file_path = "PharmaDrugSales.csv"
seq_len = 96
forecast_len = 24

dataset = TimeSeriesDataset(file_path, seq_len, forecast_len, split='test')

num_channels = dataset.X.shape[1]

# ----------------------------
# Load model
# ----------------------------
model = TinyTTM(num_channels, seq_len, forecast_len)
model.load_state_dict(torch.load("ttm_model.pth"))
model.eval()

# ----------------------------
# Get predictions + errors
# ----------------------------
errors = []

with torch.no_grad():
    for i in range(len(dataset)):
        x, y = dataset[i]
        x = x.unsqueeze(0)

        pred = model(x)

        error = torch.mean((pred - y.unsqueeze(0)) ** 2).item()
        errors.append(error)

errors = np.array(errors)

# ----------------------------
# Detect anomalies
# ----------------------------
threshold = np.mean(errors) + 2 * np.std(errors)

anomalies = np.where(errors > threshold)[0]

print("Anomaly Threshold:", threshold)
print("Anomalies found at indices:", anomalies)

# ----------------------------
# Plot
# ----------------------------
plt.figure()
plt.plot(errors, label="Prediction Error")
plt.axhline(threshold, color='r', linestyle='--', label="Threshold")
plt.scatter(anomalies, errors[anomalies], color='red', label="Anomalies")
plt.title("Anomaly Detection using TTM")
plt.legend()
plt.show()