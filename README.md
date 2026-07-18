# 📚 Student Marks Prediction Using Machine Learning

A beginner-friendly AI/ML mini project that predicts a student's marks based on the number of study hours, using a **Linear Regression** model. It demonstrates the core workflow of supervised machine learning — data collection, model training, evaluation, and prediction — along with an interactive desktop GUI.

---

## 🧠 Project Description

This project uses historical data of study hours vs. marks obtained to train a Linear Regression model. Once trained, the model can predict the expected marks for any new number of study hours entered by the user.

Two versions are included:
- **`student_marks_prediction.py`** — a terminal-based script showing the full ML pipeline (data prep, training, evaluation metrics, single prediction, and a saved graph).
- **`mark_prediction_gui.py`** — an interactive desktop app (Tkinter) with a live-updating graph and prediction history.

---

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn (Linear Regression)
- Matplotlib (visualization)
- Tkinter (GUI)

---

## ✨ Key Features

- Takes study hours as input
- Predicts expected marks (0–100 range)
- Visualizes the regression line against actual data
- GUI version keeps a running history of predictions
- Simple, beginner-friendly implementation of supervised ML

---

## 📂 Project Structure

```
studenttracker/
├── student_marks_prediction.py   # Terminal script (training + evaluation + prediction)
├── mark_prediction_gui.py        # Interactive GUI version
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## ⚙️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   cd YOUR_REPO_NAME
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

**Terminal version** (shows training, evaluation metrics, and a saved plot):
```bash
python student_marks_prediction.py
```

**GUI version** (interactive window with live graph and history):
```bash
python mark_prediction_gui.py
```

---

## 📊 How It Works

1. **Data Collection** — A sample dataset of study hours and corresponding marks is loaded into a Pandas DataFrame.
2. **Train/Test Split** — The data is split 80/20 into training and testing sets.
3. **Model Training** — A `LinearRegression` model from Scikit-learn is fit on the training data.
4. **Evaluation** — The model is evaluated on the test set using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R² score.
5. **Prediction** — Given a new number of study hours, the trained model predicts the expected marks.

---

## 🎯 Learning Outcomes

- Understanding the basics of Machine Learning
- Working with datasets using Pandas
- Training and testing ML models with Scikit-learn
- Making predictions using a trained model
- Building a simple GUI around an ML model

---

## 📌 Project Level

Beginner (Mini Project)

---

## 📄 License

This project is open-source and available for learning purposes.
