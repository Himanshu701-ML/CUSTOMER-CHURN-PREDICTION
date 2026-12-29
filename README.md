# Customer Churn Prediction using XGBoost

## Project Overview
This project uses Machine Learning to predict whether a customer is likely to leave a telecommunications service (Customer Churn Prediction).

An XGBoost Classifier is used to make predictions based on customer information, subscription details, and service usage.

The project also includes an interactive web application built using Streamlit, allowing users to enter customer details and receive churn predictions.

## Objectives
- Predict customer churn using Machine Learning.
- Understand important factors influencing customer churn.
- Apply data preprocessing and feature engineering.
- Build an interactive application for real-time predictions.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Matplotlib / Seaborn

## Machine Learning Workflow
1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Feature Encoding
6. Feature Scaling
7. Model Training using XGBoost
8. Model Deployment using Streamlit

## Project Structure
```text
CUSTOMER-CHURN-PREDICTION/
│
├── app.py
├── requirements.txt
├── xgboost.pkl
├── scaler_xgboost.pkl
├── columns_xgboost.pkl
└── README.md
```

## Installation and Setup

**1. Clone the repository**
```bash
git clone https://github.com/Himanshu701-ML/CUSTOMER-CHURN-PREDICTION.git
```

**2. Navigate to the project directory**
```bash
cd CUSTOMER-CHURN-PREDICTION
```

**3. Install the required libraries**
```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**
```bash
streamlit run app.py
```

## Model Used
**XGBoost Classifier**

XGBoost is an ensemble learning algorithm based on gradient boosting. It builds decision trees sequentially to improve predictive performance.

## Application Features
- User-friendly Streamlit interface.
- Customer information input.
- Automated preprocessing and feature transformation.
- Customer churn prediction.
- Churn probability display.

## Future Improvements
- Improve model performance through hyperparameter tuning.
- Add model evaluation metrics and visualizations.
- Deploy the application online.
- Add feature importance analysis.

## Author
**Himanshu**

GitHub: [Himanshu701-ML](https://github.com/Himanshu701-ML)

---

*This project was developed as part of my Machine Learning learning journey.*
