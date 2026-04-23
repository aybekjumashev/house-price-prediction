# House Price Prediction (Ames Housing)

This project uses Machine Learning to predict home sale prices in Ames, Iowa. It leverages the **Ames Housing dataset** and implements an **XGBoost Regressor** to achieve high prediction accuracy.

## 📊 Performance Metrics
- **RMSE:** ~$22,875 (Root Mean Squared Error)
- **MAE:** ~$14,256 (Mean Absolute Error)
- **R² Score:** 0.9347 (Model explains 93.5% of variance)

## 🛠 Tech Stack
- **Python** (Pandas, NumPy)
- **Scikit-learn** (Preprocessing, Metrics)
- **XGBoost** (Gradient Boosting Model)
- **Matplotlib/Seaborn** (Visualization)

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run training script: `python src/train.py`

## 📈 Key Insights
- **Log Transformation:** Applied to the target variable (`SalePrice`) to handle skewness (1.74).
- **Key Features:** `Overall Qual`, `Gr Liv Area`, and `Total Bsmt SF` were the most significant predictors of price.
- **Handling Missing Values:** Used median imputation for numeric features and mode imputation for categorical features.

## 📁 Repository Structure
- `data/`: Contains the dataset.
- `notebooks/`: EDA and visualization results.
- `src/`: Core training and preprocessing logic.