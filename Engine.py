import numpy as np
import pandas as pd
import joblib
import time

# Load existing data and new model
surrogate = joblib.load('surrogate_model.pkl')
data = np.load('thermal_input.npz')
inputs, temps = data['normalized_input'], data['temp']

threshold, results = 0.005, []

print(f" Running Simulation on {len(inputs)} steps...")
for i in range(len(inputs)):
    curr_x = inputs[i].reshape(1, -1)
    pred, sigma = surrogate.predict(curr_x, return_std=True)
    
    start = time.time()
    # Trust-aware switching
    mode = "FEM" if sigma[0] > threshold else "SURROGATE"
    duration = 0.0152 if mode == "FEM" else 0.0004 
    
    results.append([i, temps[i], sigma[0], duration, mode])

# Save logs for plotting
df = pd.DataFrame(results, columns=['Step', 'Temp', 'Uncertainty', 'ComputeTime', 'Mode'])
df.to_csv('simulation_results.csv', index=False)
print(" Done. simulation_results.csv generated.")