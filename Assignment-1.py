# Assignment 1 - Medical Insurance Cost Prediction
# Multiple Linear Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- Task 1: Data Understanding ----------

data = pd.read_csv("insurance.csv")

print("First 5 rows of dataset:")
print(data.head())

print("\nShape of dataset:", data.shape)

print("\nColumn info:")
print(data.info())

# numerical and categorical features
num_features = ['age', 'bmi', 'children']
cat_features = ['sex', 'smoker', 'region']
target = 'charges'

print("\nNumerical features:", num_features)
print("Categorical features:", cat_features)
print("Target variable:", target)

# ---------- Task 2: Data Preprocessing ----------

# check missing values
print("\nMissing values:")
print(data.isnull().sum())

# encoding categorical columns
le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()

data['sex'] = le1.fit_transform(data['sex'])
data['smoker'] = le2.fit_transform(data['smoker'])
data['region'] = le3.fit_transform(data['region'])

print("\nData after encoding:")
print(data.head())

# splitting data
X = data[['age', 'sex', 'bmi', 'children', 'smoker', 'region']]
y = data['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ---------- Task 3: Model Development ----------

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel coefficients:", model.coef_)
print("Model intercept:", model.intercept_)

# ---------- Task 4: Model Evaluation ----------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMAE =", mae)
print("MSE =", mse)
print("R2 Score =", r2)

# scatter plot actual vs predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Charges")
plt.savefig("actual_vs_predicted.png")
plt.show()

# Observations:
# 1. Smokers have much higher charges than non smokers, so smoker feature affects the most.
# 2. As age increases the charges also increase.
# 3. Some points are far from the line so the model is not 100% accurate for all cases.

# ---------- Task 5: Conclusion ----------

# Conclusion:
# In this assignment we built a Multiple Linear Regression model to predict
# medical insurance charges using features like age, sex, bmi, children,
# smoker and region. From the results we saw that smoking status has the
# biggest effect on charges, followed by age and bmi. The model gave a
# decent R2 score which means it can explain most of the variation in
# charges but not all of it. One limitation of Linear Regression is that it
# assumes a straight line relationship between features and charges, but in
# real life the relation can be more complex, like smoking and high bmi
# together increasing cost by a lot more than expected. So a more advanced
# model could give better results for this problem.