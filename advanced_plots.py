import pandas as pd
import matplotlib.pyplot as plt

# Example results (replace with your real results)
data = {
    "Model": ["TinyTTM", "LSTM", "GRU", "Transformer"],
    "MSE": [0.95, 1.20, 1.10, 1.05],
    "Params": [97328, 200000, 180000, 500000],
    "Time": [6, 12, 10, 20]
}

df = pd.DataFrame(data)

# ----------------------------
# 1️⃣ Accuracy Comparison
# ----------------------------
plt.figure()
plt.bar(df["Model"], df["MSE"])
plt.title("Model Accuracy Comparison (MSE)")
plt.ylabel("MSE (Lower is Better)")
plt.show()

# ----------------------------
# 2️⃣ Parameter Comparison
# ----------------------------
plt.figure()
plt.bar(df["Model"], df["Params"])
plt.title("Model Size Comparison")
plt.ylabel("Number of Parameters")
plt.show()

# ----------------------------
# 3️⃣ Time Comparison
# ----------------------------
plt.figure()
plt.bar(df["Model"], df["Time"])
plt.title("Training Time Comparison")
plt.ylabel("Time (seconds)")
plt.show()

# ----------------------------
# 4️⃣ Efficiency Plot (IMPORTANT 🔥)
# ----------------------------
plt.figure()
plt.scatter(df["Params"], df["MSE"])

for i, txt in enumerate(df["Model"]):
    plt.annotate(txt, (df["Params"][i], df["MSE"][i]))

plt.xlabel("Parameters")
plt.ylabel("MSE")
plt.title("Efficiency Trade-off (Size vs Accuracy)")
plt.show()