import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from pandas.api.types import is_numeric_dtype
import warnings

warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath):
    print("1. Loading data...")
    df = pd.read_csv(filepath, na_values=['NA', 'N/A', '', ' '])

    print("2. Cleaning and Preprocessing data...")
    cols_to_drop =['Pool QC', 'Misc Feature', 'Alley', 'Fence', 'Mas Vnr Type', 'Order', 'PID']
    df = df.drop(columns=cols_to_drop, errors='ignore')

    for col in df.columns:
        if is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna("Unknown")

    X = df.drop(columns=['SalePrice'])
    
    y = np.log1p(df['SalePrice'])

    X = pd.get_dummies(X, drop_first=True)

    return X, y

def main():
    data_path = 'data/AmesHousing.csv'
    X, y = load_and_preprocess_data(data_path)

    print("3. Splitting data into Train and Test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("4. Training XGBoost Model...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=300, 
        learning_rate=0.05, 
        max_depth=5, 
        random_state=42
    )
    xgb_model.fit(X_train, y_train)

    print("5. Evaluating the Model...")
    y_pred_log = xgb_model.predict(X_test)

    y_pred = np.expm1(y_pred_log)
    y_test_actual = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
    mae = mean_absolute_error(y_test_actual, y_pred)
    r2 = r2_score(y_test_actual, y_pred)

    print("\n" + "="*40)
    print("MODEL EVALUATION METRICS (Test Data)")
    print("="*40)
    print(f"RMSE (Root Mean Squared Error): ${rmse:,.2f}")
    print(f"MAE  (Mean Absolute Error):     ${mae:,.2f}")
    print(f"R2 Score:                       {r2:.4f}")
    print("="*40)
    
    
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 1. Actual vs Predicted Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test_actual, y=y_pred, alpha=0.5)
    plt.plot([y_test_actual.min(), y_test_actual.max()], [y_test_actual.min(), y_test_actual.max()], 'r--', lw=2)
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.title('Actual vs Predicted House Prices')
    plt.savefig('notebooks/actual_vs_predicted.png')
    print("\nGraph saved: notebooks/actual_vs_predicted.png")

    # 2. Feature Importance Plot (Top 10)
    plt.figure(figsize=(10, 6))
    importances = pd.Series(xgb_model.feature_importances_, index=X.columns)
    importances.nlargest(10).plot(kind='barh', color='skyblue')
    plt.title('Top 10 Most Important Features')
    plt.xlabel('Relative Importance Score')
    plt.savefig('notebooks/feature_importance.png')
    print("Graph saved: notebooks/feature_importance.png")

if __name__ == "__main__":
    main()