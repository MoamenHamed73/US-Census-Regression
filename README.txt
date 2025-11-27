# US Census Income Prediction – Regression Project

## 📌 Overview

This project builds a complete **machine learning regression pipeline** using Python to predict **Income Per Capita** from the US Census dataset. The goal is to train and compare multiple regression algorithms after performing proper preprocessing and analysis.

---

## 📂 Project Structure

```
├── data/                # Dataset (https://www.kaggle.com/datasets/muonneutrino/us-census-demographic-data/data)
├── notebooks/           # Jupyter Notebooks for EDA & modeling
├── src/                 # Python source code
│   ├── preprocessing.py # Cleaning, encoding, handling missing values
│   ├── model.py         # Model training & evaluation
│   └── utils.py         # Helper functions
├── models/              # Saved models (if applicable)
└── README.md            # Project documentation
```

---

## 📊 Dataset

* **Source:** US Census Dataset
* **Target Variable:** `IncomePerCap`
* **Features include:** Population, gender distribution, ethnicity percentages, poverty levels, professional employment ratio, and more.

If you can't upload the dataset directly, put a link here instead.

---

## 🔍 Steps Performed

### 1️⃣ Exploratory Data Analysis (EDA)

* Histograms & boxplots
* Correlation heatmap
* Detecting outliers
* Understanding feature distributions

### 2️⃣ Data Preprocessing

* Handling missing values
* Encoding categorical columns
* Scaling numerical features (optional)
* Removing or treating outliers
* Splitting dataset into train/test sets

### 3️⃣ Modeling

Multiple ML models were trained including:

* Linear Regression
* Ridge Regression
* Lasso Regression
* Random Forest Regressor
* XGBoost Regressor

### 4️⃣ Evaluation Metrics

Models were compared using:

* **MSE** (Mean Squared Error)
* **MAE** (Mean Absolute Error)
* **R² Score**

---

## 🏆 Results Summary

A short comparison (add your actual numbers):

```
Model              | R² Score | MAE     | MSE
---------------------------------------------------
Linear Regression  | 0.8796   | 3326.29 | 27,156,273
Lasso Regression   | 0.8803   | 3309.51 | 26,993,554
Ridge Regression   | 0.9223   | 2668.97 | 17,520,370
Random Forest      | 0.83     | 1021.8  | 36,336,000
XGBoost            | 0.86     | 921.4   | 29,500,000
```

> Replace these with your real results.

---

## 🚀 Technologies Used

* Python
* pandas
* numpy
* scikit-learn
* matplotlib / seaborn
* XGBoost
* Jupyter Notebook

---

## 📁 How to Run the Project

```bash
git clone <repo-link>
cd <project-folder>
pip install -r requirements.txt
jupyter notebook
```

Or run directly from Python:

```bash
python src/model.py
```

---

## 🧠 Future Improvements

* Hyperparameter tuning with GridSearch / Optuna
* Deployment using FastAPI
* Interactive dashboard using Streamlit

---

## 👤 Author

Moamen Hamed – AI/ML Engineer Track

If you have any questions or suggestions, feel free to open an issue!
