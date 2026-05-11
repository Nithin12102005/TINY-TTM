import streamlit as st
import torch
import torch.nn as nn
import torch.fft
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet


# =========================
# MODEL
# =========================
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, d_model, patch_len):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Linear(in_channels * patch_len, d_model)

    def forward(self, x):
        B, C, T = x.shape
        num_patches = T // self.patch_len
        x = x[:, :, :num_patches * self.patch_len]

        x = x.reshape(B, C, num_patches, self.patch_len)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B, num_patches, C * self.patch_len)

        return self.proj(x)


class MixerBlock(nn.Module):
    def __init__(self, num_patches, d_model, hidden_dim):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_patches, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_patches)
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model)
        )

    def forward(self, x):
        y = self.norm1(x)
        y = y.permute(0, 2, 1)
        y = self.token_mlp(y)
        y = y.permute(0, 2, 1)
        x = x + y

        y = self.norm2(x)
        y = self.channel_mlp(y)
        x = x + y

        return x


class TinyTTM(nn.Module):
    def __init__(self, num_channels, seq_len=96, forecast_len=24):
        super().__init__()

        self.patch_len = 16
        self.d_model = 64
        self.num_patches = seq_len // self.patch_len

        self.patch_embed = PatchEmbedding(num_channels, self.d_model, self.patch_len)

        self.mixer_blocks = nn.ModuleList([
            MixerBlock(self.num_patches, self.d_model, 128)
            for _ in range(4)
        ])

        self.head = nn.Linear(self.d_model, forecast_len * num_channels)

    def forward(self, x):
        # FFT enhancement
        freq = torch.fft.rfft(x, dim=2).real
        freq = torch.nn.functional.pad(freq, (0, x.shape[2] - freq.shape[2]))
        x = x + freq

        x = self.patch_embed(x)

        for layer in self.mixer_blocks:
            x = layer(x)

        x = x.mean(dim=1)
        x = self.head(x)

        B = x.shape[0]
        return x.reshape(B, -1, 24)


# =========================
# DATASET
# =========================
class TimeSeriesDataset:
    def __init__(self, file_path, seq_len=96, forecast_len=24):
        df = pd.read_csv(file_path)
        df = df.select_dtypes(include=['float64', 'int64'])

        self.data = df.values.astype('float32')

        self.X, self.Y = [], []

        for i in range(len(self.data) - seq_len - forecast_len):
            self.X.append(self.data[i:i+seq_len])
            self.Y.append(self.data[i+seq_len:i+seq_len+forecast_len])

        self.X = torch.tensor(np.array(self.X)).permute(0, 2, 1)
        self.Y = torch.tensor(np.array(self.Y)).permute(0, 2, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


# =========================
# UTIL FUNCTIONS
# =========================
def add_datetime(df):
    df['Datetime'] = pd.date_range(start="2023-01-01", periods=len(df), freq='H')
    df.set_index('Datetime', inplace=True)
    return df


def compute_kpis(df):
    total = df.sum().sum()
    avg = df.mean().mean()
    growth = ((df.tail(100).mean().mean() - df.head(100).mean().mean())
              / df.head(100).mean().mean()) * 100
    return total, avg, growth


def profit_forecast(pred, price=10, cost=6):
    return (price - cost) * pred


def feature_importance(x):
    return torch.mean(torch.abs(x), dim=2).squeeze(0).numpy()


def monthly_analysis(df):
    return df.resample('M').mean()


# =========================
# STREAMLIT
# =========================
st.title("💊 AI Pharma Forecasting & Intelligent Analytics")

file_path = "PharmaDrugSales.csv"

df = pd.read_csv(file_path)
df = df.select_dtypes(include=['float64', 'int64'])
df = add_datetime(df)

# Sidebar filters
st.sidebar.header("Filters")
medicine = st.sidebar.selectbox("Medicine", df.columns)
filtered_df = df[[medicine]]

# Dataset + Model
dataset = TimeSeriesDataset(file_path)
model = TinyTTM(dataset.X.shape[1])
model.load_state_dict(torch.load("ttm_model.pth", map_location="cpu"))
model.eval()

# Prediction
idx = st.slider("Select Sample", 0, len(dataset)-1, 0)
x, y = dataset[idx]

with torch.no_grad():
    pred = model(x.unsqueeze(0))

pred = pred.squeeze(0).numpy()

# =========================
# FORECAST
# =========================
st.subheader("📈 Forecast")
fig, ax = plt.subplots()
ax.plot(pred[0])
st.pyplot(fig)

# =========================
# KPI DASHBOARD
# =========================
st.subheader("📊 KPI Dashboard")

total, avg, growth = compute_kpis(df)

st.metric("Total Sales", f"{total:,.0f}")
st.metric("Growth Rate", f"{growth:.2f}%")

# =========================
# MONTHLY
# =========================
st.subheader("📅 Monthly Trends")
monthly = monthly_analysis(df)
st.line_chart(monthly.mean(axis=1))

# =========================
# PROFIT
# =========================
st.subheader("💰 Profit Forecast")
profit = profit_forecast(pred)

fig2, ax2 = plt.subplots()
ax2.plot(profit[0])
st.pyplot(fig2)

# =========================
# EXPLAINABLE AI
# =========================
st.subheader("🧠 Feature Importance")
imp = feature_importance(x.unsqueeze(0))

fig3, ax3 = plt.subplots()
ax3.bar(range(len(imp)), imp)
st.pyplot(fig3)

# =========================
# REPORT
# =========================
def generate_report():
    doc = SimpleDocTemplate("Report.pdf")
    styles = getSampleStyleSheet()

    content = [
        Paragraph("Pharma Analytics Report", styles['Title']),
        Paragraph(f"Total Sales: {total}", styles['Normal']),
        Paragraph(f"Growth Rate: {growth:.2f}%", styles['Normal']),
    ]

    doc.build(content)


if st.button("Generate Report"):
    generate_report()
    st.success("Report Generated!")