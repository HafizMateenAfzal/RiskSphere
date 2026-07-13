# RiskSphere | Loan Default Prediction & Risk Classification

A minimalist, high-end Machine Learning web application that predicts borrower credit risk and default probability. 

🚀 **[Live Demo on Streamlit Community Cloud](https://share.streamlit.io/)** *(Placeholder)*

---

## 💼 Business Context

*   **Problem Statement**: Manual loan underwriting is slow and prone to subjective inconsistencies, increasing credit default rates.
*   **Business Value**: By classifying applicants into risk tiers (**Safe**, **Medium Risk**, and **High Risk**), lenders can automate routine approvals and flag borderline applications for manual compliance checks.

---

## 🛠️ Tech Stack

*   **Logic & Modeling**: Python, NumPy, Pandas, Scikit-Learn (`RandomForestClassifier`)
*   **Serialization**: Joblib
*   **Interface**: Streamlit (custom CSS container branding, responsive forms)

---

## 📂 Project Structure

```
├── train_model.py  # Generates synthetic data, trains model, exports using joblib
├── app.py          # Interactive Streamlit application interface
├── requirements.txt# Exact pinned dependencies
├── README.md       # Project details & setup documentation
└── model.pkl       # Serialized Random Forest model (generated artifact)
```

---

## 🚀 How to Run Locally

### 1. Install Dependencies
Ensure you are using **Python 3.14** (or set up a local virtual environment), then install the pinned requirements:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Compile the synthetic credit dataset and train the Random Forest model:
```bash
python train_model.py
```
This saves the trained model as `model.pkl`.

### 3. Launch the Application
Run the Streamlit interactive dashboard:
```bash
python -m streamlit run app.py
```

---

## ☁️ Streamlit Community Cloud Deployment Note

To prevent Python pickle or version mismatches during deployment:
1. Push all project files to a GitHub repository.
2. Link the repository to Streamlit Share.
3. Open **Advanced settings** in the Streamlit deployment dashboard, set the **Python version** to **3.14**, and deploy.
