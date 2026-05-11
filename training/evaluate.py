
import torch
from torch.utils.data import DataLoader

def evaluate(model, test_dataset):

    loader = DataLoader(test_dataset, batch_size=32)
    model.eval()

    total_mse = 0

    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb)
            total_mse += torch.mean((pred - yb) ** 2).item()

    print("Test MSE:", total_mse/len(loader))
