import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

data = {
    "Hours": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0,
              5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    "Marks": [10, 16, 21, 27, 33, 38, 44, 50, 55,
              61, 67, 72, 78, 84, 89, 95, 99, 100]
}

df = pd.DataFrame(data)
print("Sample Dataset:")
print(df.head(), "\n")

X = df[["Hours"]]   
y = df["Marks"]      

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"Model Coefficient (slope): {model.coef_[0]:.2f}")
print(f"Model Intercept: {model.intercept_:.2f}\n")

y_pred = model.predict(X_test)

results = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
print("Test Results:")
print(results, "\n")

mae = metrics.mean_absolute_error(y_test, y_pred)
mse = metrics.mean_squared_error(y_test, y_pred)
r2 = metrics.r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.2f}\n")

def predict_marks(hours: float) -> float:
    """Predict marks for a given number of study hours."""
    predicted = model.predict([[hours]])[0]
    return max(0, min(100, predicted))


if __name__ == "__main__":
    try:
        study_hours = float(input("Enter number of study hours: "))
        predicted_marks = predict_marks(study_hours)
        print(f"\nPredicted Marks for {study_hours} study hours: "
              f"{predicted_marks:.2f}")
    except ValueError:
        print("Please enter a valid number.")

    plt.scatter(X, y, color="blue", label="Actual Data")
    plt.plot(X, model.predict(X), color="red", label="Regression Line")
    plt.xlabel("Hours Studied")
    plt.ylabel("Marks Obtained")
    plt.title("Study Hours vs Marks (Linear Regression)")
    plt.legend()
    plt.savefig("study_hours_vs_marks.png")
    print("\nA plot 'study_hours_vs_marks.png' has been saved showing "
          "the regression line.")