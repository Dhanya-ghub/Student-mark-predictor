import tkinter as tk
from tkinter import messagebox
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics

data = {
    "Hours": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0,
              5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    "Marks": [10, 16, 21, 27, 33, 38, 44, 50, 55,
              61, 67, 72, 78, 84, 89, 95, 99, 100]
}
df = pd.DataFrame(data)

X = df[["Hours"]]
y = df["Marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2 = metrics.r2_score(y_test, y_pred)
mae = metrics.mean_absolute_error(y_test, y_pred)


def predict_marks(hours: float) -> float:
    predicted = model.predict(pd.DataFrame({"Hours": [hours]}))[0]
    return max(0, min(100, predicted))

class MarksPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Student Marks Predictor")
        self.root.geometry("560x600")
        self.root.resizable(False, False)

        tk.Label(
            root, text="📚 Student Marks Predictor",
            font=("Segoe UI", 18, "bold")
        ).pack(pady=15)

        tk.Label(
            root, text=f"Model trained on {len(df)} records  |  "
                       f"R² = {r2:.2f}  |  Avg. error = ±{mae:.1f} marks",
            font=("Segoe UI", 9), fg="gray"
        ).pack()

        input_frame = tk.Frame(root)
        input_frame.pack(pady=20)

        tk.Label(
            input_frame, text="Enter study hours:",
            font=("Segoe UI", 12)
        ).grid(row=0, column=0, padx=5)

        self.hours_entry = tk.Entry(input_frame, font=("Segoe UI", 12), width=10)
        self.hours_entry.grid(row=0, column=1, padx=5)
        self.hours_entry.bind("<Return>", lambda event: self.predict())

        tk.Button(
            input_frame, text="Predict Marks", font=("Segoe UI", 11, "bold"),
            bg="#4CAF50", fg="white", command=self.predict, padx=10, pady=5
        ).grid(row=0, column=2, padx=10)

        # Result label
        self.result_label = tk.Label(
            root, text="Enter hours and click Predict",
            font=("Segoe UI", 14), fg="#333"
        )
        self.result_label.pack(pady=10)

        tk.Label(root, text="Prediction History:", font=("Segoe UI", 10, "bold")).pack()
        self.history_box = tk.Listbox(root, width=50, height=6, font=("Segoe UI", 10))
        self.history_box.pack(pady=5)

      
        self.fig, self.ax = plt.subplots(figsize=(5, 3.2))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(pady=10)
        self.draw_chart()

    def draw_chart(self, highlight=None):
        self.ax.clear()
        self.ax.scatter(df["Hours"], df["Marks"], color="steelblue", label="Data")
        self.ax.plot(df["Hours"], model.predict(df[["Hours"]]),
                     color="red", label="Regression Line")
        if highlight:
            self.ax.scatter([highlight[0]], [highlight[1]],
                             color="orange", s=90, zorder=5, label="Your Prediction")
        self.ax.set_xlabel("Hours Studied")
        self.ax.set_ylabel("Marks")
        self.ax.legend(fontsize=8)
        self.ax.set_title("Study Hours vs Marks", fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw()

    def predict(self):
        raw = self.hours_entry.get().strip()
        try:
            hours = float(raw)
            if hours < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid positive number of hours.")
            return

        marks = predict_marks(hours)
        self.result_label.config(
            text=f"📊 Predicted Marks for {hours} hrs: {marks:.2f} / 100"
        )
        self.history_box.insert(0, f"{hours} hrs  →  {marks:.2f} marks")
        self.draw_chart(highlight=(hours, marks))
        self.hours_entry.delete(0, tk.END)


if __name__ == "__main__":
    root = tk.Tk()
    app = MarksPredictorApp(root)
    root.mainloop()