import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Dataset Load
data = pd.read_csv("data/Student_Marks.csv")

# Data Check
print(data.head())

# Input (Hours) and Output (Marks)
X = data[['Hours']]
y = data['Marks']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Create
model = LinearRegression()

# Model Train
model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

print("\nPredicted Marks:")
print(prediction)