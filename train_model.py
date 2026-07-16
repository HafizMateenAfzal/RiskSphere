import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report

def train_model():
    # 1. Load data from loan_data.csv (with fallback to loan_data.csv.csv)
    csv_path = 'loan_data.csv'
    if not os.path.exists(csv_path) and os.path.exists('loan_data.csv.csv'):
        csv_path = 'loan_data.csv.csv'
        
    print(f"Loading loan dataset from: {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Print the row count and Default class balance after loading
    row_count = len(df)
    print(f"Total row count loaded: {row_count}")
    
    print("\nDefault Class Balance:")
    class_counts = df['Default'].value_counts()
    class_pcts = df['Default'].value_counts(normalize=True) * 100
    for val in sorted(class_counts.index):
        print(f"  Class {val}: {class_counts[val]} ({class_pcts[val]:.2f}%)")

    # 2. Rename and derive columns to match what app.py expects:
    # salary <- Income
    # credit_score <- CreditScore
    # employment_years <- MonthsEmployed / 12
    # loan_amount_requested <- LoanAmount
    # debt_to_income_ratio <- DTIRatio (already a 0-1 ratio, no conversion needed)
    # existing_loans_count <- NumCreditLines (clipped to 0-5)
    print("\nMapping, renaming, and deriving features...")
    df['salary'] = df['Income']
    df['credit_score'] = df['CreditScore']
    df['employment_years'] = df['MonthsEmployed'] / 12.0
    df['loan_amount_requested'] = df['LoanAmount']
    df['debt_to_income_ratio'] = df['DTIRatio']
    df['existing_loans_count'] = df['NumCreditLines'].clip(lower=0, upper=5)
    
    # Keep only the 6 required features and target column
    features = [
        'salary', 
        'employment_years', 
        'credit_score', 
        'existing_loans_count', 
        'debt_to_income_ratio', 
        'loan_amount_requested'
    ]
    
    # 3. Handle missing values (impute, don't drop rows)
    # We will impute any missing values in features using the median
    print("Handling missing values (imputing with median)...")
    for col in features:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        
    # 4. Cap extreme outliers in salary and loan_amount_requested using percentile capping (1st and 99th percentiles)
    print("Capping extreme outliers in salary and loan_amount_requested (1st & 99th percentiles)...")
    for col in ['salary', 'loan_amount_requested']:
        lower_cap = df[col].quantile(0.01)
        upper_cap = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lower_cap, upper=upper_cap)

    # 5. Stratified train/test split on Default
    X = df[features]
    y = df['Default']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 6. Train RandomForestClassifier
    print("\nTraining RandomForestClassifier (binary classification)...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # 7. Evaluate model performance
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print("\nModel Evaluation Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 8. Print feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    print("\nFeature Importances:")
    for f in range(X.shape[1]):
        print(f"  {features[indices[f]]}: {importances[indices[f]]:.4f}")
        
    # 9. Save the trained model to model.pkl using joblib
    # NOTE: This model is now a binary classifier (0 = No Default, 1 = Default).
    # Callers (such as app.py or other APIs) must use model.predict_proba(input_data)[0][1]
    # to obtain the default probability, instead of expecting the old 3-class output.
    model_filename = 'model.pkl'
    print(f"\nSaving binary model to {model_filename} using joblib...")
    joblib.dump(model, model_filename)
    
    print("Training process complete!")

if __name__ == '__main__':
    train_model()
