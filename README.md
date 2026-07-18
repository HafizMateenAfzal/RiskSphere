# 🏦 RiskSphere | Loan Default Risk Classifier

RiskSphere is an intelligent, high-end loan default risk classifier designed for credit underwriting and lending decisioning. It evaluates key applicant metrics to forecast the likelihood of default, helping banks and FinTech institutions automate and streamline credit approvals.

---

## 💼 Business Context & "How It Works"

Lenders evaluate loan applications based on historical repayment habits, financial obligations, and capacity. RiskSphere leverages machine learning to compute the probability of default based on **6 key input features**:

1. **Annual Salary**: Verifiable gross income of the applicant.
2. **Employment History (Years)**: Number of years in current job or steady career path (derived from months of employment).
3. **Credit Score**: FICO score indicating creditworthiness (ranging from 300 to 850).
4. **Existing Active Loans**: Number of credit accounts the borrower currently has open (capped at 5).
5. **Debt-to-Income (DTI) Ratio**: Total monthly debt obligations divided by gross monthly income (a ratio between 0 and 1).
6. **Requested Loan Amount**: The principal amount requested for the loan.

### Under-the-Hood Classifier & Risk Tiering

The application does not output a raw 3-class prediction directly from the model. Instead:
- The core algorithm is a binary **Random Forest classifier** trained to predict the probability of default (Class 1).
- The Streamlit interface captures the predicted probability of default and maps it to **3 risk tiers** using defined business logic:
  - **✅ Safe / Low Risk**: Default probability **< 30%** (eligible for automated approval).
  - **⚠️ Medium Risk**: Default probability between **30% and 60%** (conditional approval or manual review recommended).
  - **🚨 High Risk / Default Warning**: Default probability **> 60%** (high likelihood of default, automatic rejection recommended).

### Model Performance & Limitations

- **ROC-AUC Score**: The tuned model's ROC-AUC is ~0.65, indicating moderate (not strong) discrimination between defaulters and non-defaulters. This reflects real statistical noise in the underlying dataset rather than a bug.
- **Feature Importance**: Importance is fairly distributed: salary (~30%), loan_amount_requested (~23%), employment_years (~21%), credit_score (~13%), debt_to_income_ratio (~10%), and existing_loans_count (~3%). Note that credit score is not the single dominant factor the way conventional underwriting intuition might expect, since the model reflects the actual relationships present in this dataset.
- **Transparency**: This is disclosed for transparency and reflects an honest evaluation of the model rather than an inflated performance claim.

---

## 📊 Data Source

The model is trained on a real dataset: **Kaggle's Loan Default Prediction Dataset (~255,000 records)**.
- **Dataset Source**: [nikhil1e9/loan-default on Kaggle](https://www.kaggle.com/datasets/nikhil1e9/loan-default)
- **Scale**: Over 255,000 credit profiles detailing repayment history and applicant demographics.

---

## 🛠️ Tech Stack

- **Logic & Modeling**: Python, NumPy, Pandas, Scikit-Learn (`RandomForestClassifier`)
- **Serialization**: Joblib
- **User Interface**: Streamlit (with customized CSS styling and metrics dashboards)

---

## 🚀 Local Setup & Installation

Follow these steps to run RiskSphere on your local system:

### 1. Prerequisites & Installation
Ensure you have Python installed. Clone the repository and install the project dependencies:
```bash
pip install -r requirements.txt
```

### 2. Prepare the Data
Ensure that `loan_data.csv` (or the fallback file name `loan_data.csv.csv`) is present in the project root directory.

### 3. Train the Model
Compile the dataset, run preprocessing, train the binary Random Forest classifier, and serialize the trained model to `model.pkl`:
```bash
python train_model.py
```

### 4. Launch the Dashboard
Run the Streamlit application to start the interactive evaluation interface:
```bash
streamlit run app.py
```
Open the provided local URL (typically `http://localhost:8501`) in your browser to evaluate applicant risks.
