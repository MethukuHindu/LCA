import pickle
import torch
import pandas as pd

# -----------------------------
# Load Model + Files
# -----------------------------
print("Loading AI model...")

model = torch.load("lca_lstm_model.pt")
model.eval()

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("features.pkl", "rb") as f:
    feature_columns = pickle.load(f)

print("System Ready!\n")

# -----------------------------
# Take User Input
# -----------------------------
print("Enter Material Details:\n")

material = input("Material Name: ")
temperature = float(input("Temperature (°C): "))
energy = float(input("Energy Used (MJ/kg): "))
recycled = float(input("Recycled Content (0 to 1): "))

# -----------------------------
# Create Input Data
# -----------------------------
data = pd.DataFrame([{
    "temperature": temperature,
    "energy_used": energy,
    "recycled_content": recycled
}])

# Ensure correct feature order
data = data.reindex(columns=feature_columns, fill_value=0)

# Scale input
data_scaled = scaler.transform(data)

# Convert to tensor
input_tensor = torch.tensor(data_scaled, dtype=torch.float32)

# -----------------------------
# Prediction
# -----------------------------
with torch.no_grad():
    output = model(input_tensor).numpy()

ced = round(float(output[0][0]), 2)
gwp = round(float(output[0][1]), 2)

# -----------------------------
# Recommendations
# -----------------------------
recommendations = []

if recycled < 0.5:
    recommendations.append("Increase recycled material usage")

if energy > 50:
    recommendations.append("Reduce energy consumption")

if temperature > 1500:
    recommendations.append("Optimize furnace temperature")

if not recommendations:
    recommendations.append("Process is efficient")

# -----------------------------
# Output
# -----------------------------
print("\n" + "="*50)
print("   SUSTAINABILITY ANALYSIS RESULT")
print("="*50)

print(f"\nMaterial: {material}")
print(f"CED: {ced} MJ/kg")
print(f"GWP: {gwp} kg CO2")

print("\nRecommendations:")
for r in recommendations:
    print(f"- {r}")

print("="*50)