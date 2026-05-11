import torch
import numpy as np
import matplotlib.pyplot as plt

from models.ttm_model import TinyTTM
from data.dataset import TimeSeriesDataset

# ==========================================
# SETTINGS
# ==========================================

file_path = "PharmaDrugSales.csv"

seq_len = 96
forecast_len = 24

# ==========================================
# LOAD DATASET
# ==========================================

test_data = TimeSeriesDataset(
    file_path,
    seq_len=seq_len,
    forecast_len=forecast_len,
    split='test'
)

num_channels = test_data.X.shape[1]

# ==========================================
# LOAD MODEL
# ==========================================

model = TinyTTM(
    num_channels=num_channels,
    seq_len=seq_len,
    forecast_len=forecast_len
)

model.load_state_dict(torch.load("ttm_model.pth"))

model.eval()

print("Model Loaded Successfully!")

# ==========================================
# TAKE ONE TEST SAMPLE
# ==========================================

x_sample, y_true = test_data[10]

x_sample = x_sample.unsqueeze(0)

# ==========================================
# MODEL PREDICTION
# ==========================================

with torch.no_grad():

    prediction = model(x_sample)

prediction = prediction.squeeze(0).numpy()
y_true = y_true.numpy()

# ==========================================
# COMBINE ALL DRUG SALES
# ==========================================

# Sum all medicine categories together

actual_total_sales = np.sum(y_true, axis=0)

predicted_total_sales = np.sum(prediction, axis=0)

# ==========================================
# SMOOTH CURVE FOR BETTER VISUALIZATION
# ==========================================

def smooth_curve(data, window=3):

    smoothed = np.convolve(
        data,
        np.ones(window)/window,
        mode='same'
    )

    return smoothed

actual_total_sales = smooth_curve(actual_total_sales)

predicted_total_sales = smooth_curve(predicted_total_sales)

# ==========================================
# PLOT
# ==========================================

plt.figure(figsize=(14,7))

# Actual Curve
plt.plot(
    actual_total_sales,
    linewidth=4,
    label="Actual Overall Drug Sales"
)

# Predicted Curve
plt.plot(
    predicted_total_sales,
    linewidth=4,
    linestyle='--',
    label="Predicted Overall Drug Sales"
)

# ==========================================
# GRAPH SETTINGS
# ==========================================

plt.title(
    "Overall Pharmaceutical Demand Forecast",
    fontsize=22
)

plt.xlabel(
    "Forecast Time Steps",
    fontsize=15
)

plt.ylabel(
    "Total Drug Sales",
    fontsize=15
)

plt.legend(fontsize=14)

plt.grid(True)

plt.tight_layout()

plt.show()