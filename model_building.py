# model_development.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def train_model():
    # 1. Load the dataset
    # Ensure 'train.csv' is in the same directory. 
    # Download from Kaggle: House Prices - Advanced Regression Techniques
    try:
        df = pd.read_csv('train.csv')
        print("Dataset loaded successfully.")
    except FileNotFoundError:
        print("Error: 'train.csv' not found. Please ensure the dataset is in the folder.")
        return

    # 2. Feature Selection
    # We are selecting 6 specific features + the target variable
    features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'YearBuilt']
    target = 'SalePrice'
    
    X = df[features]
    y = df[target]

    # 3. Data Preprocessing
    # a. Handling missing values (Filling with median is robust for numerical data)
    print("Handling missing values...")
    X = X.fillna(X.median())

    # b. Feature Scaling
    # Random Forest is tree-based and does not strictly require scaling, 
    # so we will skip standardization to keep the pipeline simple.

    # 4. Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Model Implementation: Random Forest Regressor
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # 6. Evaluation
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Model Performance ---")
    print(f"MAE:  ${mae:,.2f}")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")

    # 7. Save the trained model
    joblib.dump(model, 'house_price_model.pkl')
    print("\nModel saved as 'house_price_model.pkl'")

if __name__ == "__main__":
    train_model()