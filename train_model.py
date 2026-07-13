import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def generate_synthetic_data(num_samples=5000, random_seed=42):
    """
    Generates a realistic synthetic loan application dataset using numpy/pandas.
    """
    np.random.seed(random_seed)
    
    # 1. Salary (annual, realistic distribution e.g. 20k–150k)
    salary = np.random.randint(20000, 150000, size=num_samples)
    
    # 2. Employment years (0–40)
    employment_years = np.round(np.random.exponential(scale=6.0, size=num_samples), 1)
    employment_years = np.clip(employment_years, 0.0, 40.0)
    
    # 3. Credit score (300–850)
    credit_score = np.random.randint(300, 850, size=num_samples)
    
    # 4. Existing loans count (0–5)
    existing_loans_count = np.random.randint(0, 6, size=num_samples)
    
    # 5. Debt to income ratio (0–1, realistic skew using a beta distribution)
    # Most borrowers will have DTI between 0.15 and 0.45, with some tail up to 1.0
    debt_to_income_ratio = np.round(np.random.beta(a=2.5, b=5.0, size=num_samples), 2)
    
    # 6. Loan amount requested (1k–100k)
    loan_amount_requested = np.random.randint(1000, 100000, size=num_samples)
    
    df = pd.DataFrame({
        'salary': salary,
        'employment_years': employment_years,
        'credit_score': credit_score,
        'existing_loans_count': existing_loans_count,
        'debt_to_income_ratio': debt_to_income_ratio,
        'loan_amount_requested': loan_amount_requested
    })
    
    # Determine risk target using logical rules plus noise
    # Higher score = higher risk of default
    base_score = np.zeros(num_samples)
    
    # Credit score contribution
    base_score[credit_score < 580] += 35
    base_score[(credit_score >= 580) & (credit_score < 670)] += 15
    base_score[(credit_score >= 670) & (credit_score < 740)] += 0
    base_score[credit_score >= 740] -= 15
    
    # Debt-to-income contribution
    base_score[debt_to_income_ratio > 0.50] += 30
    base_score[(debt_to_income_ratio > 0.36) & (debt_to_income_ratio <= 0.50)] += 15
    base_score[debt_to_income_ratio <= 0.36] -= 5
    
    # Existing loans count contribution
    base_score[existing_loans_count > 3] += 15
    base_score[(existing_loans_count >= 2) & (existing_loans_count <= 3)] += 5
    
    # Loan-to-Income (LTI) ratio contribution
    lti = loan_amount_requested / salary
    base_score[lti > 3.0] += 25
    base_score[(lti > 1.5) & (lti <= 3.0)] += 10
    base_score[lti <= 1.5] -= 5
    
    # Employment history contribution
    base_score[employment_years < 2.0] += 10
    base_score[(employment_years >= 2.0) & (employment_years < 5.0)] += 0
    base_score[employment_years >= 5.0] -= 10
    
    # Add statistical noise (Gaussian) to make it realistic and non-trivial
    noise = np.random.normal(0, 10, size=num_samples)
    final_score = base_score + noise
    
    # Classify target label: Safe (0) / Medium Risk (1) / High Risk (2)
    risk_tier = np.zeros(num_samples, dtype=int)
    risk_tier[final_score < 10] = 0        # Safe
    risk_tier[(final_score >= 10) & (final_score < 40)] = 1  # Medium Risk
    risk_tier[final_score >= 40] = 2       # High Risk
    
    df['risk_tier'] = risk_tier
    return df

def train_model():
    print("Generating synthetic credit applications dataset...")
    df = generate_synthetic_data(num_samples=5000, random_seed=42)
    
    # Check class distribution
    print("\nRisk Tier Distribution:")
    counts = df['risk_tier'].value_counts().sort_index()
    total = len(df)
    labels = {0: "Safe", 1: "Medium Risk", 2: "High Risk"}
    for k, v in counts.items():
        print(f"  {labels[k]} ({k}): {v} ({v/total*100:.1f}%)")
        
    X = df.drop(columns=['risk_tier'])
    y = df['risk_tier']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\nTraining RandomForestClassifier...")
    # Initialize Random Forest Classifier
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Medium Risk", "High Risk"]))
    
    # Save the model using joblib
    model_filename = 'model.pkl'
    print(f"Saving model to {model_filename} using joblib...")
    joblib.dump(model, model_filename)
    
    print("Training process complete!")

if __name__ == '__main__':
    train_model()
