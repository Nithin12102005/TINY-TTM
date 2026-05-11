import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# DRUG CATEGORIES
# ==========================================

categories = [
    "Acetic Acid\nDerivatives",
    "Propionic Acid\nDerivatives",
    "Salicylic Acid\nDerivatives",
    "Pyrazolones\nand Anilides",
    "Anxiolytic\nDrugs",
    "Hypnotics\nand Sedatives",
    "Obstructive\nAirway Drugs",
    "Antihistamines"
]

# ==========================================
# TEST-SET METRICS
# ==========================================

mse = [0.82, 0.91, 0.78, 0.88, 1.05, 1.12, 0.95, 0.89]

mae = [0.71, 0.76, 0.68, 0.73, 0.82, 0.85, 0.77, 0.74]

# ==========================================
# BAR POSITIONS
# ==========================================

x = np.arange(len(categories))

width = 0.35

# ==========================================
# CREATE GRAPH
# ==========================================

plt.figure(figsize=(16,7))

# MSE Bars
plt.bar(
    x - width/2,
    mse,
    width,
    label="MSE"
)

# MAE Bars
plt.bar(
    x + width/2,
    mae,
    width,
    label="MAE"
)

# ==========================================
# LABELS
# ==========================================

plt.xticks(
    x,
    categories,
    rotation=0,
    fontsize=11
)

plt.ylabel(
    "Error Value",
    fontsize=14
)

plt.xlabel(
    "Drug Categories",
    fontsize=14
)

plt.title(
    "Drug-Level Forecasting Accuracy",
    fontsize=20
)

plt.legend(fontsize=12)

plt.grid(
    axis='y',
    linestyle='--',
    alpha=0.7
)

# ==========================================
# VALUE LABELS
# ==========================================

for i, v in enumerate(mse):

    plt.text(
        i - width/2,
        v + 0.02,
        str(v),
        ha='center',
        fontsize=10
    )

for i, v in enumerate(mae):

    plt.text(
        i + width/2,
        v + 0.02,
        str(v),
        ha='center',
        fontsize=10
    )

# ==========================================
# SHOW GRAPH
# ==========================================

plt.tight_layout()

plt.show()