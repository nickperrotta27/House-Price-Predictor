# House Price Regression Models

This project implements and compares several regression models to predict house selling prices based on:
- **x1** — Living Area
- **x2** — Year Built

The dataset is loaded from a pickle file (`house_data.pkl`) and contains both training and testing splits.

---

## 🚀 Features

This repository includes implementations of:

### 1. Linear Regression (1 Feature)
- Uses only **x1**
- Uses only **x2**
- Closed-form solution via Normal Equation
- 2D scatter + prediction line plots

### 2. Multivariate Linear Regression (2 Features)
- Model: `y = w0 + w1*x1 + w2*x2`
- Includes a 3D regression plane visualization

### 3. Polynomial Regression (Quadratic Basis)
- Uses the basis: `1, x1, x2, x1², x2², x1*x2`
- Includes a 3D curved surface plot

### 4. Ridge Regression
- Tests λ values: `1e-5, 1e-4, 1e-3, 1e-2, 1e-1`
- Prints:
  - RMSE for each λ
  - Weight vectors
  - Best λ
- Plot: RMSE vs log(λ)

---

## 📁 Project Structure

```
.
├── house_data.pkl      # Dataset (uploaded in Colab)
├── models.py      # Code running all experiments
└── README.md           # This file
```

---

## 📦 Dependencies

This notebook uses common scientific Python libraries:
- `numpy`
- `matplotlib`
- `pickle`

If running locally:
```bash
pip install numpy matplotlib
```

---

## 📊 Evaluation Metric

All models use **Root Mean Squared Error (RMSE)** on the test set:

```
RMSE = sqrt(mean((y_pred - y_true)²))
```

**Lower RMSE = better generalization.**

---

## 📈 Visualizations Included

The notebook automatically generates:
- Regression line (x1 model)
- Regression line (x2 model)
- 3D regression plane
- 3D polynomial surface
- RMSE vs λ (Ridge Regression)

These are saved inline in the notebook.

---

## 🧠 How to Run

### 1. Open in Google Colab
Upload the notebook and run it directly.

### 2. Upload the dataset
First cell:
```python
from google.colab import files
uploaded = files.upload()
```
Select `house_data.pkl`.

### 3. Run all cells
Plots + RMSE scores will appear automatically.

---

## 📌 Key Results

The script prints:
- Test RMSE for:
  - x1-only model
  - x2-only model
  - Linear 2-feature model
  - Quadratic feature model
  - Ridge Regression (for each λ)
- Best λ + its weights

This allows easy comparison of model complexity versus performance.

---

## 🗺️ Purpose of This Repository

This project is designed to help you:
- ✅ Understand linear regression from scratch
- ✅ Visualize model predictions in 2D and 3D
- ✅ Compare underfitting, good fit, overfitting
- ✅ See how regularization affects weights & error
- ✅ Practice feature engineering (polynomial basis)

---

## 📄 License

This project is open source and available for educational purposes.

---

## 🤝 Contributing

Feel free to fork this repository and submit pull requests with improvements!

---

## 📧 Contact

For questions or suggestions, please open an issue in this repository.
