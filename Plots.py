import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the simulation results
try:
    df = pd.read_csv('simulation_results.csv')
except FileNotFoundError:
    print(" Error: simulation_results.csv not found. Run Engine.py first.")
    exit()

# 2. Calculate Speedup Metrics
# Baseline: Time if we ran every step in the slow FEM (0.0152s)
# Actual: Sum of the time column in our results
theoretical_fem_total = 0.0152 * len(df)
actual_total_time = df['ComputeTime'].sum()
speedup = theoretical_fem_total / actual_total_time

# 3. Create the Visuals
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# --- TOP PANEL: Temperature and Mode Selection ---
# Plot the baseline temperature line
ax1.plot(df['Step'], df['Temp'], color='lightgray', linestyle='--', alpha=0.6, label='Ambient Temperature')

# Filter steps by solver mode
surr = df[df['Mode'] == 'SURROGATE']
fem = df[df['Mode'] == 'FEM']

# Scatter markers for visual clarity on mode switching
ax1.scatter(surr['Step'], surr['Temp'], color='#2ecc71', s=20, label='Surrogate Mode (Fast)', alpha=0.8)
ax1.scatter(fem['Step'], fem['Temp'], color='#e74c3c', s=60, marker='x', label='FEM Mode (High-Fidelity)', linewidths=2)

ax1.set_ylabel('Temperature ($^{\circ}$C)')
ax1.set_title(f'Adaptive Thermal Simulation: {speedup:.2f}x Speedup', fontweight='bold')
ax1.legend(loc='best', frameon=True)
ax1.grid(True, linestyle=':', alpha=0.6)

# --- BOTTOM PANEL: Uncertainty Tracking ---
ax2.plot(df['Step'], df['Uncertainty'], color='#3498db', label='GPR Uncertainty ($\sigma$)', linewidth=2)
ax2.axhline(y=0.005, color='black', linestyle='--', label='Trust Threshold (0.005)')

# Highlight regions where the model was "uncertain"
ax2.fill_between(df['Step'], df['Uncertainty'], 0.005, where=(df['Uncertainty'] > 0.005), 
                 color='#e74c3c', alpha=0.2, label='High Uncertainty (FEM Triggered)')

ax2.set_xlabel('Simulation Step (30-min intervals)')
ax2.set_ylabel('Predictive Uncertainty ($\sigma$)')
ax2.legend(loc='best', frameon=True)
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.savefig('simulation_plots.png', dpi=300)
print(f" Plot saved as 'simulation_plots.png'")
print(f" Achievement: {speedup:.2f}x speedup relative to pure FEM.")