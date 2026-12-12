# Heart Disease Prediction Using Logistic Regression

## Project Overview

This project implements a machine learning classification model to predict the presence or absence of heart disease based on patient health indicators. It uses Logistic Regression with hyperparameter tuning to improve model performance and explores feature coefficients to support model interpretability.

The model achieved a test accuracy of **81.48%**.

## Project Objectives

- Develop a binary classification model for heart disease prediction.
- Prepare and standardize the dataset for machine learning.
- Optimize model hyperparameters using GridSearchCV.
- Evaluate model performance using classification metrics.
- Explore feature coefficients and visualize model performance.

## Dataset

The dataset is obtained from [Kaggle – Heart Disease](https://www.kaggle.com/datasets/neurocipher/heartdisease) using KaggleHub.

| Attribute | Details |
|---|---|
| Total records | 270 |
| Input features | 13 |
| Missing values | None observed |
| Target variable | Heart Disease |
| Absence (0) | 150 |
| Presence (1) | 120 |
| Training/testing split | 80:20 |

Input features include age, sex, chest pain type, blood pressure, cholesterol, fasting blood sugar, EKG results, maximum heart rate, exercise angina, ST depression, slope of ST, number of vessels and thallium.

## Technologies Used

- Python
- Jupyter Notebook / Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- KaggleHub

## Methodology

1. Download and load the dataset.
2. Inspect the dataset structure and descriptive statistics.
3. Encode the target variable into binary values.
4. Separate input features and target variable.
5. Perform a stratified 80:20 train-test split.
6. Standardize features using StandardScaler.
7. Train Logistic Regression using GridSearchCV with five-fold cross-validation.
8. Evaluate the model on the test dataset.
9. Visualize the confusion matrix, feature coefficients and ROC curve.

## Model Configuration

| Hyperparameter | Best value |
|---|---|
| C | 0.001 |
| Penalty | L2 |
| Solver | liblinear |
| Maximum iterations | 1000 |
| Cross-validation | 5 folds |

## Model Performance

| Metric | Result |
|---|---:|
| Test accuracy | 81.48% |
| Weighted precision | 0.82 |
| Weighted recall | 0.81 |
| Weighted F1-score | 0.82 |

### Confusion Matrix

| Actual / Predicted | Absence | Presence |
|---|---:|---:|
| Absence | 24 | 6 |
| Presence | 4 | 20 |

The model correctly classified 44 out of 54 test samples.

## Data Visualizations

The notebook includes:

- Confusion matrix heatmap
- Logistic Regression feature coefficient bar chart
- Receiver Operating Characteristic (ROC) curve

Thallium, number of vessels and chest pain type have the largest positive coefficients in the fitted model. These coefficients describe model associations and do not establish causal relationships.

## How to Run

1. Download or clone this repository.
2. Install the required dependencies:

```bash
pip install notebook kagglehub pandas numpy scikit-learn matplotlib seaborn
```

3. Launch Jupyter Notebook:

```bash
jupyter notebook
```

4. Open `LRM_(DHIA) (2).ipynb`.
5. Run all cells in sequence. The dataset is downloaded automatically through KaggleHub.

Alternatively, upload the notebook to Google Colab and run all cells.

## Limitations

The dataset is relatively small, and the model has not been externally validated. Feature scaling is performed before cross-validation in the current implementation; a scikit-learn Pipeline would allow scaling to be fitted separately within each cross-validation fold.

This project is intended for educational and research purposes only and is not a clinical diagnostic tool.
