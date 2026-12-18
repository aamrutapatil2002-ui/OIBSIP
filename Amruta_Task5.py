"""House Price Prediction using Linear Regression.
Generated from the Amruta_Task5 Jupyter Notebook.
Note: Update the dataset path below to the location of train.csv on your computer.
"""


# ===== Notebook code cell 1 =====

# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Display settings
pd.set_option('display.max_columns', None)

print("Libraries imported successfully!")

# ===== Notebook code cell 2 =====
import os

folder_path = r"C:\Users\ammu\Downloads\Amruta_Task5_House_Price_Prediction"

print(os.listdir(folder_path))

# ===== Notebook code cell 3 =====
import pandas as pd

file_path = r"C:\Users\ammu\Downloads\Amruta_Task5_House_Price_Prediction\train.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

df.head()

# ===== Notebook code cell 4 =====
# Check dataset information
df.info()

# ===== Notebook code cell 5 =====
# Count missing values in each column
missing_values = df.isnull().sum()

# Display columns that have missing values
missing_values = missing_values[missing_values > 0].sort_values(ascending=False)

print("Columns with Missing Values:")
print(missing_values)

print("\nTotal Missing Values:", df.isnull().sum().sum())

# ===== Notebook code cell 6 =====
# Statistical summary of numerical columns
df.describe()

# ===== Notebook code cell 7 =====
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))

sns.histplot(df['SalePrice'], kde=True)

plt.title('Distribution of House Prices')
plt.xlabel('Sale Price')
plt.ylabel('Frequency')

plt.show()

# ===== Notebook code cell 9 =====
# Select numerical columns
numeric_df = df.select_dtypes(include=['number'])

# Find correlation with SalePrice
price_corr = numeric_df.corr()['SalePrice'].sort_values(ascending=False)

# Select the 10 most positively correlated features
top_features = price_corr.head(10).index

# Create correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df[top_features].corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Correlation Heatmap - Top House Price Features')
plt.show()

# ===== Notebook code cell 10 =====
# Remove Id and SalePrice from input features
X = df.drop(['Id', 'SalePrice'], axis=1)

# Target variable
y = df['SalePrice']

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

# ===== Notebook code cell 11 =====
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# ===== Notebook code cell 12 =====
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(include=['number']).columns
categorical_features = X_train.select_dtypes(include=['object']).columns

# Handle numerical missing values
numeric_transformer = SimpleImputer(strategy='median')

# Handle categorical missing values and encode them
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Fit on training data and transform both datasets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Preprocessing completed successfully!")
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

# ===== Notebook code cell 13 =====
from sklearn.linear_model import LinearRegression

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train_processed, y_train)

print("Linear Regression Model trained successfully!")

# ===== Notebook code cell 14 =====
# Predict house prices
y_pred = model.predict(X_test_processed)

# Display actual and predicted prices
results = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': y_pred
})

print("House Price Predictions:")
display(results.head(10))

# ===== Notebook code cell 15 =====
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Calculate evaluation metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results")
print("------------------------")
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# ===== Notebook code cell 16 =====
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.title('Actual vs Predicted House Prices')
plt.xlabel('Actual Sale Price')
plt.ylabel('Predicted Sale Price')

plt.show()

# ===== Notebook code cell 17 =====
# Calculate residuals
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))

plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')

plt.title('Residual Plot - Linear Regression')
plt.xlabel('Predicted House Price')
plt.ylabel('Residuals')

plt.show()

# ===== Notebook code cell 18 =====
# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Create coefficient dataframe
coefficients = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': model.coef_
})

# Find the 10 most influential features by absolute coefficient
coefficients['Absolute_Coefficient'] = coefficients['Coefficient'].abs()

top_coefficients = coefficients.sort_values(
    by='Absolute_Coefficient',
    ascending=False
).head(10)

print("Top 10 Important Features:")
display(top_coefficients)

# ===== Notebook code cell 19 =====
from sklearn.linear_model import Ridge

# Create Ridge Regression model
ridge_model = Ridge(alpha=1.0)

# Train Ridge model
ridge_model.fit(X_train_processed, y_train)

# Make predictions
ridge_pred = ridge_model.predict(X_test_processed)

# Evaluate Ridge model
ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(ridge_mse)
ridge_r2 = r2_score(y_test, ridge_pred)

print("Ridge Regression Results")
print("------------------------")
print("MSE:", round(ridge_mse, 2))
print("RMSE:", round(ridge_rmse, 2))
print("R2 Score:", round(ridge_r2, 4))

# ===== Notebook code cell 20 =====
comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Ridge Regression'],
    'MSE': [mse, ridge_mse],
    'RMSE': [rmse, ridge_rmse],
    'R2 Score': [r2, ridge_r2]
})

display(comparison)

# Identify the model with the better R2 score
best_model = comparison.loc[
    comparison['R2 Score'].idxmax(), 'Model'
]

print("Better Model based on R2 Score:", best_model)
