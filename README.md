# 🚗 Car Price Prediction System

An end-to-end Machine Learning application that predicts the **Manufacturer's Suggested Retail Price (MSRP)** of a car based on its specifications.

The project covers the complete machine learning lifecycle, including data preprocessing, exploratory data analysis, feature engineering, model training, hyperparameter tuning, evaluation and deployment using Streamlit.

## 🌐 Live Demo

**[Launch Car Price Prediction Dashboard](https://car-price-prediction-ml01.streamlit.app/)**

## 📌 Project Overview

The objective of this project is to build a regression-based machine learning system that estimates car prices using vehicle characteristics such as manufacturer, model, year, engine horsepower, fuel type, transmission and vehicle category.

The application provides:
- Interactive car price predictions.
- Data exploration and visualization.
- Comparison of multiple regression models.
- Actual vs. predicted price analysis.
- Prediction error distribution.
- Decision Tree feature importance.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Frontend | Streamlit |
| Development | Google Colab, VS Code |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
Car_Price_Prediction/
│
├── data/
│   ├── car_MSRP.csv
│   ├── prediction_results.csv
│   └── model_comparison.csv
│
├── notebooks/
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── models/
│   └── model.pkl
│
├── app/
│   └── app.py
│
├── requirements.txt
├── test_prediction.py
├── .gitignore
└── README.md
```

## 🔄 Project Workflow

### Sprint 1: Data Understanding and Preprocessing
- Loaded and explored the car MSRP dataset.
- Handled duplicate records and missing values.
- Performed exploratory data analysis.
- Identified and investigated outliers.
- Applied categorical encoding and feature scaling.
- Prepared training and testing datasets.

### Sprint 2: Model Building and Evaluation
Implemented and evaluated regression algorithms:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

Also explored price-category classification using:
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- Naive Bayes

Evaluated regression models using MAE, RMSE and R².

### Sprint 3: Model Optimization
- Created engineered features such as car age, average MPG and horsepower per cylinder.
- Performed feature selection and comparison.
- Applied GridSearchCV and RandomizedSearchCV.
- Evaluated optimized models.
- Selected the Decision Tree Regressor as the final regression model.
- Saved the trained model using Joblib.

### Sprint 4: Deployment and MLOps
- Built a reusable prediction pipeline.
- Developed an interactive Streamlit dashboard.
- Integrated the saved model with the frontend.
- Implemented data insights and model performance visualizations.
- Managed source code using Git and GitHub.
- Deployed the application using Streamlit Community Cloud.

## 📊 Model Performance

The following results were obtained during model evaluation:

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Linear Regression | 4,047.60 | 11,871.31 | 0.9709 |
| Decision Tree | **3,474.97** | **11,375.18** | **0.9733** |
| Random Forest | 3,733.46 | 23,798.95 | 0.8831 |
| Gradient Boosting | 6,263.83 | 14,122.25 | 0.9588 |

**Final Model: Decision Tree Regressor**

The optimized Decision Tree achieved the best R² score and lowest MAE among the evaluated regression candidates.

*Note: The Linear Regression result is the Sprint 2 baseline; the other listed results are from the Sprint 3 optimization evaluation.*

## 📈 Dashboard Features

1. **Home:** Project overview and dataset summary.
2. **Price Prediction:** Estimates car prices from user-provided specifications.
3. **Data Insights:** Explores price distributions, manufacturers, horsepower and vehicle characteristics.
4. **Model Performance:** Compares regression models and visualizes prediction accuracy, errors and feature importance.

## 🖥️ Application Screenshots

### Home Dashboard
![Home Dashboard](screenshots/home.png/)

### Car Price Prediction
![Price Prediction](screenshots/price_prediction.png)

### Data Insights
![Data Insights](screenshots/data_insights.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/vaishnavi-564/Car-Price-Prediction-ML.git
```

### 2. Navigate to the project directory

```bash
cd Car-Price-Prediction-ML
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app/app.py
```

Open the local URL displayed in the terminal.

## 📁 Dataset

The project uses a car MSRP dataset containing vehicle specifications and manufacturer suggested retail prices.

The dataset includes features such as:
- Make and model
- Manufacturing year
- Engine horsepower and cylinders
- Fuel type and transmission
- Driven wheels
- Vehicle size and style
- City and highway MPG
- Popularity
- MSRP (target variable)

## 🎯 Key Learning Outcomes

- End-to-end machine learning development.
- Data preprocessing and exploratory analysis.
- Regression model implementation and evaluation.
- Feature engineering and hyperparameter optimization.
- Scikit-learn pipeline development.
- Model serialization and prediction.
- Interactive dashboard development.
- GitHub version control and cloud deployment.

## 👩‍💻 Author

**Kakarala Vaishnavi**

B.Tech in Computer Science and Engineering

GitHub: [vaishnavi-564](https://github.com/vaishnavi-564)

LinkedIn: [Connect with me](https://linkedin.com/in/vaishnavi-kakarala-317a66259/)

---

⭐ If you find this project interesting, feel free to explore the repository and live application.