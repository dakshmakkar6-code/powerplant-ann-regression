# Power Plant Energy Output Prediction using Artificial Neural Networks (PyTorch)

## 1. Project Overview
End-to-end regression pipeline using PyTorch with modular project structure.

This project develops a regression-based Artificial Neural Network (ANN) to predict the electrical energy output of a combined cycle power plant using environmental conditions.

The objective is to model the nonlinear relationship between atmospheric variables and power generation using a feedforward neural network implemented in PyTorch.

This project demonstrates:

- Supervised regression modeling
- Data preprocessing and scaling
- Neural network architecture design
- Model training with validation tracking
- Model selection and checkpointing
- Performance evaluation using MSE and R²

---

## 2. Problem Statement

Combined cycle power plants generate electricity using gas and steam turbines. The amount of electricity produced depends on environmental variables such as:

- Ambient temperature
- Exhaust vacuum
- Ambient pressure
- Relative humidity

The goal of this project is:

> To predict the net hourly electrical energy output (PE) based on these atmospheric measurements.

This is a regression problem where the target variable (PE) is continuous.

---

## 3. Dataset Description

### Dataset: Combined Cycle Power Plant Data

The dataset contains hourly measurements collected over several years.

### Features (Input Variables)

| Feature | Description |
|----------|-------------|
| AT | Ambient Temperature |
| V | Exhaust Vacuum |
| AP | Ambient Pressure |
| RH | Relative Humidity |

### Target Variable

| Variable | Description |
|-----------|-------------|
| PE | Net Hourly Electrical Energy Output |

---

### Data Distribution

- Total samples: ~9,500+
- Train/Test split: 80% training / 20% testing
- No missing values detected
- All input features are continuous numeric variables

Before training:
- Features are standardised using `StandardScaler`
- Training set is used to compute scaling parameters
- Test set is transformed using the same scaler (no data leakage)

---

## 4. Data Preprocessing

Steps performed:

1. Load CSV data using Pandas
2. Separate features (X) and target (y)
3. Train/test split using `train_test_split`
4. Standardise features using `StandardScaler`
5. Convert NumPy arrays to PyTorch tensors
6. Create `TensorDataset` and `DataLoader` for batch training

Batch size used: 32

---

## 5. Model Architecture

The Artificial Neural Network consists of:

- Input Layer: 4 neurons (one per feature)
- Hidden Layer 1: 6 neurons + ReLU activation
- Hidden Layer 2: 6 neurons + ReLU activation
- Output Layer: 1 neuron (regression output)

Activation Function:
- ReLU (Rectified Linear Unit)

Loss Function:
- Mean Squared Error (MSE)

Optimizer:
- Adam Optimizer

The architecture is implemented in `src/model.py`.

---

## 6. Training Procedure

Training is performed for 100 epochs.

At each epoch:
- Forward pass
- Loss computation
- Backpropagation
- Weight update
- Validation loss calculation

The model with the lowest validation loss is saved as:

models/best_model.pt

Validation loss is tracked across epochs to monitor overfitting.

---

## 7. Evaluation Metrics

Two primary metrics are used:

### 1. Mean Squared Error (MSE)
Measures the average squared difference between predicted and actual values.

Lower MSE indicates better model performance.

### 2. R² Score (Coefficient of Determination)
Measures how well the model explains variance in the target variable.

- R² = 1 → Perfect prediction
- R² = 0 → Model predicts mean only
- R² < 0 → Poor model

---

## 8. Project Structure

powerplant-ann-regression/
│
├── data/
│   └── powerplant_data.csv
│
├── models/
│   └── best_model.pt
│
├── notebooks/
│   └── ANN_Regression.ipynb
│
├── src/
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE

### src Folder Explanation

- `model.py` → Defines ANN architecture
- `train.py` → Training pipeline
- `predict.py` → Inference script
- `utils.py` → Data processing & helper functions

---

## 9. How to Run the Project

Install dependencies:

pip install -r requirements.txt

Train the model:

python -m src.train --data_path data/powerplant_data.csv --out_path models/best_model.pt --epochs 100

Run predictions:

python -m src.predict --data_path data/powerplant_data.csv --model_path models/best_model.pt

---

## 10. Key Learnings

This project demonstrates:

- End-to-end ML workflow
- Proper separation of experimentation and production code
- Avoidance of data leakage during scaling
- Validation-based model checkpointing
- Clean GitHub-ready ML structure

---

## 11. Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## 13. License

This project is licensed under the MIT License.
