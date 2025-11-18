from google.colab import files

uploaded = files.upload()

import pickle

with open("house_data.pkl", "rb") as f:
    data = pickle.load(f)

print(type(data))
try:
    print(data.keys())  # if it's a dict
except:
    print("Not a dict, maybe a tuple or list")

train_data = data["train"]
test_data = data["test"]

print(type(train_data))
print(train_data.keys())
print(type(test_data))
print(test_data.keys())

import numpy as np

# Training set
x1_train = np.array(train_data["x1"])
x2_train = np.array(train_data["x2"])
y_train  = np.array(train_data["y"])

# Testing set
x1_test = np.array(test_data["x1"])
x2_test = np.array(test_data["x2"])
y_test  = np.array(test_data["ytest"])

def fit_linear_regression(X,y):
  # Add bias column
  X_bias = np.column_stack([np.ones(X.shape[0]), X])
  # Solve normal equations: (X^T X) w = X^T y
  w = np.linalg.solve(X_bias.T @ X_bias, X_bias.T @ y)
  return w

def predict(X, w):
  X_bias = np.column_stack([np.ones(X.shape[0]), X])
  return X_bias @ w

def rmse(y_true, y_pred):
  return np.sqrt(np.mean((y_pred - y_true) ** 2))

X_train_x1 = x1_train.reshape(-1, 1)
X_test_x1 = x1_test.reshape(-1, 1)

w1 = fit_linear_regression(X_train_x1, y_train)
y_pred_x1 = predict(X_test_x1, w1)
err_x1 = rmse(y_test, y_pred_x1)

print("Test error (x1 only):", err_x1)


import matplotlib.pyplot as plt

# Sort x1 for a clean line plot
sort_idx = np.argsort(x1_test)
x1_sorted = x1_test[sort_idx]
y_pred_x1_sorted = y_pred_x1[sort_idx]

plt.figure(figsize=(6,4))
plt.scatter(x1_test, y_test, color="blue", alpha=0.5, label="Ground truth")
plt.plot(x1_sorted, y_pred_x1_sorted, color="red", label="Model prediction")
plt.xlabel("Living Area (x1)")
plt.ylabel("Selling Price (y)")
plt.title("Linear Regression using x1")
plt.legend()
plt.show()


X_train_x2 = x2_train.reshape(-1, 1)
X_test_x2 = x2_test.reshape(-1, 1)

w2 = fit_linear_regression(X_train_x2, y_train)
y_pred_x2 = predict(X_test_x2, w1)
err_x2 = rmse(y_test, y_pred_x2)

print("Test error (x2 only):", err_x2)


sort_idx = np.argsort(x2_test)
x2_sorted = x2_test[sort_idx]
y_pred_x2_sorted = y_pred_x2[sort_idx]

plt.figure(figsize=(6,4))
plt.scatter(x2_test, y_test, color="blue", alpha=0.5, label="Ground truth")
plt.plot(x2_sorted, y_pred_x2_sorted, color="red", label="Model prediction")
plt.xlabel("Year Built (x2)")
plt.ylabel("Selling Price (y)")
plt.title("Linear Regression using x2")
plt.legend()
plt.show()

X_train_both = np.column_stack([x1_train, x2_train])
X_test_both  = np.column_stack([x1_test, x2_test])

w3 = fit_linear_regression(X_train_both, y_train)
y_pred_both = predict(X_test_both, w3)
err_both = rmse(y_test, y_pred_both)
print("Test error (x1, x2):", err_both)

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Ground truth scatter
ax.scatter(x1_test, x2_test, y_test, color="blue", alpha=0.5, label="Ground truth")

# Make a prediction surface (grid)
x1_grid = np.linspace(x1_test.min(), x1_test.max(), 30)
x2_grid = np.linspace(x2_test.min(), x2_test.max(), 30)
X1, X2 = np.meshgrid(x1_grid, x2_grid)
X_grid = np.column_stack([X1.ravel(), X2.ravel()])
y_pred_grid = predict(X_grid, w3).reshape(X1.shape)

ax.plot_surface(X1, X2, y_pred_grid, color="red", alpha=0.5)

ax.set_xlabel("Living Area (x1)")
ax.set_ylabel("Year Built (x2)")
ax.set_zlabel("Selling Price (y)")
plt.title("Linear Regression using (x1, x2)")
ax.view_init(elev=10, azim=140)
ax.tick_params(axis='both', which='major', labelsize=7)
plt.show()

# Creating new basis
Phi_train = np.column_stack([
    np.ones(len(x1_train)),
    x1_train,
    x2_train,
    x1_train**2,
    x2_train**2,
    x1_train * x2_train
])

Phi_test = np.column_stack([
    np.ones(len(x1_test)),
    x1_test,
    x2_test,
    x1_test**2,
    x2_test**2,
    x1_test * x2_test
])

w_poly = np.linalg.solve(Phi_train.T @Phi_train, Phi_train.T @ y_train)

# Error and Predictions
y_pred_poly = Phi_test @ w_poly
err_poly = np.sqrt(np.mean((y_pred_poly - y_test)**2))
print("Test error (quadratic basis):", err_poly)

# === 3D scatter plot + regression surface ===
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection="3d")

# Scatter actual test data
ax.scatter(x1_test, x2_test, y_test, color="blue", alpha=0.5, label="Ground truth")

# Make a grid of (x1, x2) to show the surface
x1_grid = np.linspace(x1_test.min(), x1_test.max(), 30)
x2_grid = np.linspace(x2_test.min(), x2_test.max(), 30)
X1, X2 = np.meshgrid(x1_grid, x2_grid)

Phi_grid = np.column_stack([
    np.ones(X1.ravel().shape),
    X1.ravel(),
    X2.ravel(),
    X1.ravel()**2,
    X2.ravel()**2,
    X1.ravel() * X2.ravel()
])

y_pred_grid = Phi_grid @ w_poly
Y_grid = y_pred_grid.reshape(X1.shape)

# Plot regression surface
ax.plot_surface(X1, X2, Y_grid, color="red", alpha=0.3)

# Labels
ax.set_xlabel("Living Area (x1)")
ax.set_ylabel("Year Built (x2)")
ax.set_zlabel("Selling Price (y)")
plt.title(f"Quadratic Basis Regression, Test Error = {err_poly:.2f}")
ax.legend()
ax.view_init(elev=0, azim=140)
ax.tick_params(axis='both', which='major', labelsize=6)

plt.show()

# Prepare feature matrices with bias

X_train_both_bias = np.column_stack([np.ones(len(x1_train)), x1_train, x2_train])
X_test_both_bias  = np.column_stack([np.ones(len(x1_test)),  x1_test,  x2_test])

lambdas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

errors = []
weights = []

# Precompute X^T X and X^T y to be efficient
XtX = X_train_both_bias.T @ X_train_both_bias
Xty = X_train_both_bias.T @ y_train
p = X_train_both_bias.shape[1]

for lam in lambdas:
  A = XtX + lam * np.eye(p)
  w_ridge = np.linalg.solve(A, Xty)
  weights.append(w_ridge)

  # Predict on test set
  y_pred_ridge = X_test_both_bias @ w_ridge
  err = rmse(y_test, y_pred_ridge)
  errors.append(err)

# Convert for easier plotting
errors = np.array(errors)
weights = np.vstack(weights)

# Print
for lam, err, w, in zip(lambdas, errors, weights):
  print(f"lambda={lam:.0e} RMSE = {err:.4f} weights = {w}")

best_idx = np.argmin(errors)
print("\nBest lambda:", lambdas[best_idx], "with RMSE =", errors[best_idx])
print("Best weights:", weights[best_idx])

# Plot log-scaled to visualize better
plt.figure(figsize=(6,4))
plt.semilogx(lambdas, errors, marker="o")
plt.xlabel("Lambda (log scale)")
plt.ylabel("Test RMSE")
plt.title("Ridge Regression: Test RMSE vs Lambda")
plt.grid(True, which="both", ls="--", lw=0.5)
plt.show()
