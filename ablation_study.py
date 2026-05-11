import torch
import pandas as pd
from torch.utils.data import DataLoader
from data.dataset import TimeSeriesDataset
from models.ttm_model import TinyTTM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

file_path = "PharmaDrugSales.csv"

seq_len = 96
forecast_len = 24

dataset = TimeSeriesDataset(file_path, seq_len, forecast_len, split='test')
loader = DataLoader(dataset, batch_size=32)

def evaluate(model):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            total_loss += loss.item()

    return total_loss / len(loader)


results = []

# 1️⃣ Full Model
model_full = TinyTTM(dataset.X.shape[1]).to(device)
model_full.load_state_dict(torch.load("ttm_model.pth"))
results.append(("Full Model", evaluate(model_full)))

# 2️⃣ Reduced Layers
model_small = TinyTTM(dataset.X.shape[1], num_layers=2).to(device)
results.append(("Reduced Layers", evaluate(model_small)))

# 3️⃣ Smaller Embedding
model_small_dim = TinyTTM(dataset.X.shape[1], d_model=32).to(device)
results.append(("Small Embedding", evaluate(model_small_dim)))

# 4️⃣ No FFT (baseline)
# (Just use old model before modification)

df = pd.DataFrame(results, columns=["Model Variant", "MSE"])

print("\nAblation Study Results:\n")
print(df)