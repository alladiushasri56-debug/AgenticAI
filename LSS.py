from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

# Sample Data
X = np.array([[1],[2],[3],[4],[5]])
y = np.array([2,4,5,4,5])

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=40)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predictions:", predictions)