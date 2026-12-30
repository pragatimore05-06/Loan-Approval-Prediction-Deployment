# Loan Approval Prediction Using Machine Learning

## Project Overview

This project predicts whether a loan application is likely to be approved or rejected based on applicant details such as income, credit history, loan amount, education and repayment duration.

The project compares multiple machine learning models, performs hyperparameter tuning and deploys the best-performing model using Streamlit.

## Objectives

- Perform data preprocessing and exploratory data analysis.
- Compare different classification algorithms.
- Evaluate and validate model performance.
- Optimize hyperparameters.
- Save the trained model using Joblib.
- Deploy an interactive web application using Streamlit.

## Machine Learning Models

- Dummy Classifier (Baseline)
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Google Colab
- GitHub

## Project Workflow

1. Dataset loading and exploration
2. Data preprocessing
3. Train-validation-test split
4. Baseline model development
5. Model training and comparison
6. Cross-validation
7. Learning curve analysis
8. Hyperparameter tuning using Grid Search and Random Search
9. Model evaluation and error analysis
10. Feature importance analysis
11. Model saving using Joblib
12. Streamlit application development
13. Online deployment

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

## Input Features

- Gender
- Marital Status
- Dependents
- Education
- Self Employment
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area

## Project Structure

```text
Loan_Approval_Deployment/
│
├── app.py
├── best_model.pkl
├── requirements.txt
├── Loan_Approval_Model.ipynb
└── README.md
```

## How to Run Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Loan-Approval-Prediction-Deployment.git
```

### Step 2: Open the Project Folder

```bash
cd Loan-Approval-Prediction-Deployment
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

### Step 5: Open the Application

Open the following URL in your browser:

http://localhost:8501

## Application Features

- Interactive applicant input form
- Loan approval or rejection prediction
- Estimated approval probability
- Automatic data preprocessing
- Saved machine learning model

## Deployment

- Platform: Streamlit Community Cloud
- Source Code Hosting: GitHub
- Model Persistence: Joblib

## Demo Link

Add your deployed Streamlit application link here.

## Project Screenshots

Add screenshots of the following:

- Applicant input form
- Approved prediction
- Rejected prediction
- Model comparison
- Learning curve
- Confusion matrix

## Conclusion

This project demonstrates the complete machine learning workflow, from data preprocessing and model evaluation to hyperparameter tuning and web application deployment.

## Disclaimer

This project is developed for educational purposes only. It should not be used for actual lending decisions.
