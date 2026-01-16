import numpy as np
import pandas as pd
import joblib
import skfem as fem
from skfem.models.poisson import laplace, unit_load
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data and model
print(" Loading data...")
data = np.load('thermal_input.npz')
inputs = data['normalized_input'] 
surrogate = joblib.load('surrogate_model.pkl')

# 2. Re-setup FEM solver for Ground Truth calculation
mesh = fem.MeshTri.init_tensor(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
basis = fem.Basis(mesh, fem.ElementTriP1())
A = laplace.assemble(basis)

def solve_fem_truth(feat):
    # Physics MUST match your Builder.py logic
    load_mag = feat[0] + 0.1*feat[1] + 0.05*feat[2]
    b = unit_load.assemble(basis) * load_mag
    u = fem.solve(*fem.condense(A, b, D=mesh.boundary_nodes()))
    return np.mean(u)

# 3. Generate Comparison Data
print(" Calculating Ground Truth (FEM) for all steps...")
ground_truth = np.array([solve_fem_truth(x) for x in inputs])
predictions = surrogate.predict(inputs)

# 4. Calculate Accuracy Metrics
rmse = np.sqrt(mean_squared_error(ground_truth, predictions))
mae = np.mean(np.abs(ground_truth - predictions))
r2 = r2_score(ground_truth, predictions)

print(f"\n--- QUANTITATIVE ACCURACY ---")
print(f"RMSE: {rmse:.8f}")
print(f"MAE:  {mae:.8f}")
print(f"R2:   {r2:.6f}")

# 5. Generate Parity Plot (The "Gold Standard" for accuracy)
plt.figure(figsize=(8, 8))
plt.scatter(ground_truth, predictions, color='#3498db', alpha=0.5, label='Simulation Steps')
# Identity line (y=x)
limit = [min(ground_truth.min(), predictions.min()), max(ground_truth.max(), predictions.max())]
plt.plot(limit, limit, 'r--', lw=2, label='Perfect Agreement')

plt.xlabel('FEM Ground Truth (Reference)')
plt.ylabel('Surrogate Prediction')
plt.title(f'Parity Plot: Model Reliability\n$R^2 = {r2:.4f}$ | $RMSE = {rmse:.6f}$')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('parity_plot.png', dpi=300)

# 6. Generate Residuals Plot (Error over time)
plt.figure(figsize=(10, 4))
residuals = ground_truth - predictions
plt.plot(residuals, color='#e67e22', lw=1.5)
plt.axhline(y=0, color='black', linestyle='--')
plt.ylabel('Error (Truth - Pred)')
plt.xlabel('Simulation Step')
plt.title('Residual Distribution (Transient Accuracy)')
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('residual_plot.png', dpi=300)

print("\n Validation plots saved: 'parity_plot.png' and 'residual_plot.png'")