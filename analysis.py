import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("PharmaDrugSales.csv")

# Convert Time column
df["Time"] = pd.to_datetime(df["Time"], errors='coerce')

# Identify medicine columns (exclude date/time columns)
medicine_columns = [
    'AceticAcidDerivatives',
    'PropionicAcidDerivatives',
    'SalicylicAcidDerivatives',
    'PyrazolonesAndAnilides',
    'AnxiolyticDrugs',
    'HypnoticsSndSedativesDrugs',  # <-- Correct spelling from dataset
    'ObstructiveAirwayDrugs',
    'Antihistamines'
]

# -------------------------------
# 1️⃣ Total Demand Per Medicine
# -------------------------------

total_demand = df[medicine_columns].sum().sort_values(ascending=False)

print("\nTop Medicines by Total Demand:\n")
print(total_demand)

# Plot top medicines
plt.figure()
total_demand.plot(kind='bar')
plt.title("Total Demand by Medicine Category")
plt.ylabel("Total Sales")
plt.show()

# -------------------------------
# 2️⃣ Daily Total Demand Trend
# -------------------------------

daily_demand = df.groupby(df["Time"].dt.date)[medicine_columns].sum()

plt.figure()
daily_demand.sum(axis=1).plot()
plt.title("Daily Total Medicine Demand")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.show()

# -------------------------------
# 3️⃣ Hourly Demand Analysis
# -------------------------------

df["Hour"] = df["Time"].dt.hour
hourly_demand = df.groupby("Hour")[medicine_columns].sum()

plt.figure()
hourly_demand.sum(axis=1).plot()
plt.title("Hourly Medicine Demand")
plt.xlabel("Hour of Day")
plt.ylabel("Total Sales")
plt.show()

# -------------------------------
# 4️⃣ Highest Growing Medicine (Monthly Growth)
# -------------------------------

df["MonthPeriod"] = df["Time"].dt.to_period("M")

monthly = df.groupby("MonthPeriod")[medicine_columns].sum()

growth = monthly.diff().sum().sort_values(ascending=False)

print("\nFastest Growing Medicines:\n")
print(growth)