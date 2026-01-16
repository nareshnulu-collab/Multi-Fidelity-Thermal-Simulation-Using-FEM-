import numpy as np
import skfem as fem
from skfem.models.poisson import laplace, unit_load
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import joblib

# 1. Mesh setup
mesh = fem.MeshTri.init_tensor(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
basis = fem.Basis(mesh, fem.ElementTriP1())
A = laplace.assemble(basis)

def solve_fem(feat):
    # Physics: T_amb + Solar + Gains
    load = feat[0] + 0.1*feat[1] + 0.05*feat[2]
    b = unit_load.assemble(basis) * load
    u = fem.solve(*fem.condense(A, b, D=mesh.boundary_nodes()))
    return np.mean(u)

# 2. Synthetic Expansion to 200 Points
# We load your 'no change' data and use its mean/std to generate more samples
data = np.load('thermal_input.npz')
existing_x = data['normalized_input'] 

print(f" Original data size: {len(existing_x)}")
print(" Synthesizing 200 training points from data distribution...")

# Generate 200 points based on the distribution of your downloaded data
means = np.mean(existing_x, axis=0)
stds = np.std(existing_x, axis=0)
train_x = np.random.normal(means, stds, (200, 3))

# Generate high-fidelity labels
train_y = np.array([solve_fem(x) for x in train_x])

# 3. Model Training
# alpha=1e-5 ensures numerical stability during the fit
surrogate = GaussianProcessRegressor(kernel=C(1.0)*RBF([1,1,1]), alpha=1e-5, n_restarts_optimizer=10)
surrogate.fit(train_x, train_y)

joblib.dump(surrogate, 'surrogate_model.pkl')
print(f" 'surrogate_model.pkl' saved (Trained on {len(train_x)} points).")