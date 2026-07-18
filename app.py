import streamlit as st
import pandas as pd
import joblib
import os

# Set page configurations
st.set_page_config(
    page_title="RiskSphere | Loan Default Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Styling (CSS Injection for high-end UI/UX)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    /* Font styles */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Banner styling */
    .header-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
        position: relative;
        overflow: hidden;
    }
    .header-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 60%);
        pointer-events: none;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        font-size: 1.1rem;
        font-weight: 300;
        opacity: 0.9;
    }
    
    /* Card design */
    .card {
        background-color: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
    }
    
    /* Risk Badges */
    .risk-badge {
        padding: 1.5rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 1.5rem;
        color: white;
        font-weight: 700;
        font-size: 1.5rem;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.1);
        animation: fadeIn 0.5s ease-out;
    }
    
    .risk-safe {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border: 1px solid rgba(56, 239, 125, 0.2);
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #f857a6 0%, #ff5858 100%);
        /* Using golden-orange gradient instead for medium risk */
        background: linear-gradient(135deg, #f12711 0%, #f5af19 100%);
        border: 1px solid rgba(245, 175, 25, 0.2);
    }
    
    .risk-high {
        background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%);
        border: 1px solid rgba(239, 71, 58, 0.2);
    }
    
    /* Metrics grid */
    .metric-row {
        display: flex;
        justify-content: space-between;
        margin-bottom: 12px;
        padding-bottom: 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .metric-label {
        font-weight: 500;
        color: #8892b0;
    }
    .metric-value {
        font-weight: 600;
        color: #ccd6f6;
    }
    
    /* Input subheaders */
    .section-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #3182ce;
        margin-bottom: 1rem;
        border-left: 4px solid #3182ce;
        padding-left: 8px;
    }
    
    /* Key Risk Driver Alert */
    .driver-alert {
        background-color: rgba(229, 62, 62, 0.1);
        border-left: 4px solid #e53e3e;
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
    
    .driver-good {
        background-color: rgba(72, 187, 120, 0.1);
        border-left: 4px solid #48bb78;
        padding: 12px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Load model function
@st.cache_resource
def load_classifier():
    model_path = 'model.pkl'
    if not os.path.exists(model_path):
        return None, None
    loaded = joblib.load(model_path)
    if isinstance(loaded, dict) and 'model' in loaded:
        return loaded['model'], loaded.get('features', None)
    return loaded, None

# Load the model
model, model_features = load_classifier()

def render_footer():
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            padding: 1.5rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
        ">
            <div style="font-size: 1.1rem; font-weight: 500; margin-bottom: 0.4rem;">
                Developed by <b>Hafiz Mateen Afzal</b> ❤️
            </div>
            <div style="font-size: 0.85rem; opacity: 0.85; font-weight: 300; letter-spacing: 0.5px;">
                RCM Professional | AI & Automation Enthusiast
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# Header Block
st.markdown("""
<div class="header-container">
    <div class="header-title">🏦 RiskSphere</div>
    <div class="header-subtitle">Intelligent Loan Default Prediction & Credit Classification Engine</div>
</div>
""", unsafe_allow_html=True)

# Model check
if model is None:
    st.error("⚠️ Model file `model.pkl` not found! Please run the training script `python train_model.py` first to generate it.")
    st.stop()

# Business Context introduction
st.markdown("""
**RiskSphere** is a high-precision credit underwriting classifier that helps banks and FinTech institutions evaluate borrower credit risk. 
By assessing FICO credit scores, historical debt obligation metrics (DTI), employment stability, and requested loan sizes, it automatically classifies candidates into risk tiers (**Safe**, **Medium Risk**, or **High Risk**) to streamline lending workflows.
""")

# Layout: 2 Columns
col1, col2 = st.columns([1.1, 0.9], gap="large")

with col1:
    st.markdown('<div class="section-title">Borrower Risk Profile Input</div>', unsafe_allow_html=True)
    
    # Applicant details inputs
    with st.container():
        # Feature 1 & 6: Salary and Loan Amount
        c_sal, c_amt = st.columns(2)
        with c_sal:
            salary = st.number_input(
                "Annual Salary ($)", 
                min_value=20000, 
                max_value=150000, 
                value=75000, 
                step=5000,
                format="%d",
                help="Applicant's verifiable gross annual income."
            )
        with c_amt:
            loan_amount_requested = st.number_input(
                "Requested Loan Amount ($)", 
                min_value=1000, 
                max_value=100000, 
                value=30000, 
                step=1000,
                format="%d",
                help="Total principal amount requested for the loan."
            )
            
        # Feature 3: Credit Score
        credit_score = st.slider(
            "Credit Score", 
            min_value=300, 
            max_value=850, 
            value=680,
            help="FICO credit rating score of the applicant (300 - 850)."
        )
        # Provide helpful credit tier visual feedback
        if credit_score < 580:
            st.caption("🔴 **Subprime / Poor Credit**: Higher risk classification.")
        elif credit_score < 670:
            st.caption("🟡 **Fair Credit**: Moderate history.")
        elif credit_score < 740:
            st.caption("🟢 **Good Credit**: Strong record.")
        else:
            st.caption("🔵 **Excellent Credit**: Premium applicant status.")
            
        # Feature 2 & 4: Employment History & Existing Loans
        c_emp, c_loans = st.columns(2)
        with c_emp:
            employment_years = st.slider(
                "Employment History (Years)", 
                min_value=0.0, 
                max_value=40.0, 
                value=5.0, 
                step=0.5,
                help="Number of years in current job or steady career path."
            )
        with c_loans:
            existing_loans_count = st.number_input(
                "Existing Active Loans", 
                min_value=0, 
                max_value=5, 
                value=1,
                step=1,
                help="Total number of active credit products currently open."
            )
            
        # Feature 5: Debt to Income (DTI)
        debt_to_income_ratio = st.slider(
            "Debt-to-Income (DTI) Ratio", 
            min_value=0.0, 
            max_value=100.0, 
            value=28.0, 
            step=1.0,
            help="Monthly debt payments divided by gross monthly income."
        ) / 100.0  # Convert percentage to ratio for model input
        
        # Calculate loan-to-income ratio (LTI) for UI feedback
        lti_ratio = loan_amount_requested / salary if salary > 0 else 0
        
        # Display warning if DTI + LTI indicate high strain
        if debt_to_income_ratio > 0.45:
            st.warning("⚠️ High DTI: Monthly obligations exceed 45% of income.")
            
    # Trigger Assessment Button
    assess_btn = st.button("Assess Applicant Risk Tiers", type="primary", use_container_width=True)

with col2:
    st.markdown('<div class="section-title">Risk Assessment Output</div>', unsafe_allow_html=True)
    
    if assess_btn:
        # Input Validation
        validation_errors = []
        if not (300 <= credit_score <= 850):
            validation_errors.append("Credit score must be between 300 and 850.")
        if not (0.0 <= debt_to_income_ratio <= 1.0):
            validation_errors.append("Debt-to-Income (DTI) ratio must be between 0.0 and 1.0.")
        if not (20000 <= salary <= 150000):
            validation_errors.append("Annual Salary must be between $20,000 and $150,000.")
        if not (1000 <= loan_amount_requested <= 100000):
            validation_errors.append("Requested loan amount must be between $1,000 and $100,000.")
        if not (0.0 <= employment_years <= 40.0):
            validation_errors.append("Employment tenure must be between 0 and 40 years.")
        if not (0 <= existing_loans_count <= 5):
            validation_errors.append("Existing active loans must be between 0 and 5.")

        if validation_errors:
            for error in validation_errors:
                st.error(f"❌ Input Validation Error: {error}")
            st.stop()

        # Create input dataframe for the model
        input_data = pd.DataFrame({
            'salary': [salary],
            'employment_years': [employment_years],
            'credit_score': [credit_score],
            'existing_loans_count': [existing_loans_count],
            'debt_to_income_ratio': [debt_to_income_ratio],
            'loan_amount_requested': [loan_amount_requested]
        })
        
        # Ensure correct column ordering dynamically using training features
        if model_features is not None:
            input_data = input_data[model_features]
        
        # Make predictions
        print("Columns passed to predict_proba:", list(input_data.columns))
        print("Values passed to predict_proba:", input_data.values.tolist())
        default_probability = model.predict_proba(input_data)[0][1]
        
        # Display Results
        if default_probability < 0.30:
            st.markdown('<div class="risk-badge risk-safe">✅ SAFE / LOW RISK</div>', unsafe_allow_html=True)
            st.success(f"This applicant is classified as **Safe** with {default_probability*100:.1f}% predicted probability of default. Automated approval is recommended.")
        elif default_probability <= 0.60:
            st.markdown('<div class="risk-badge risk-medium">⚠️ MEDIUM RISK</div>', unsafe_allow_html=True)
            st.warning(f"This applicant is classified as **Medium Risk** with {default_probability*100:.1f}% predicted probability of default. Suggest conditional approval or manual verification.")
        else:
            st.markdown('<div class="risk-badge risk-high">🚨 HIGH RISK / DEFAULT WARNING</div>', unsafe_allow_html=True)
            st.error(f"This applicant is classified as **High Risk** with {default_probability*100:.1f}% predicted probability of default. Higher likelihood of default detected.")
            
        # Display Summary Table of Inputs
        st.markdown("### Profile Summary")
        
        # Calculate metric statuses
        status_credit = "Good/Excellent" if credit_score >= 670 else "Poor/Subprime"
        status_dti = "Ideal (<36%)" if debt_to_income_ratio <= 0.36 else "Elevated"
        status_lti = "Healthy (<3.0x)" if lti_ratio <= 3.0 else "High Leverage"
        
        st.markdown(f"""
        <div style="background-color: rgba(255,255,255,0.03); border-radius:10px; padding:15px; border: 1px solid rgba(255,255,255,0.05)">
            <div class="metric-row"><span class="metric-label">Credit Rating</span><span class="metric-value">{credit_score} ({status_credit})</span></div>
            <div class="metric-row"><span class="metric-label">Debt-to-Income (DTI)</span><span class="metric-value">{debt_to_income_ratio*100:.1f}% ({status_dti})</span></div>
            <div class="metric-row"><span class="metric-label">Loan-to-Income (LTI)</span><span class="metric-value">{lti_ratio:.2f}x ({status_lti})</span></div>
            <div class="metric-row"><span class="metric-label">Employment Tenure</span><span class="metric-value">{employment_years} years</span></div>
            <div class="metric-row"><span class="metric-label">Active Credit Accounts</span><span class="metric-value">{existing_loans_count}</span></div>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature-level Analysis / Key Risk Drivers
        st.markdown("### Key Factor Analysis")
        
        drivers_found = False
        
        # Look for negative flags (risk drivers)
        if credit_score < 620:
            st.markdown(f'<div class="driver-alert">⚠️ <b>Poor Credit History:</b> FICO score of {credit_score} increases risk of default.</div>', unsafe_allow_html=True)
            drivers_found = True
        if debt_to_income_ratio > 0.45:
            st.markdown(f'<div class="driver-alert">⚠️ <b>High Debt Load:</b> DTI ratio of {debt_to_income_ratio*100:.1f}% indicates borrower has high pre-existing obligations.</div>', unsafe_allow_html=True)
            drivers_found = True
        if lti_ratio > 3.0:
            st.markdown(f'<div class="driver-alert">⚠️ <b>Significant Loan Size:</b> The requested loan is {lti_ratio:.1f}x their annual salary, causing high debt service risk.</div>', unsafe_allow_html=True)
            drivers_found = True
        if employment_years < 2.0:
            st.markdown(f'<div class="driver-alert">⚠️ <b>Short Employment Tenure:</b> With only {employment_years} years, job stability is a concern.</div>', unsafe_allow_html=True)
            drivers_found = True
        if existing_loans_count > 3:
            st.markdown(f'<div class="driver-alert">⚠️ <b>High Loan Count:</b> Applicant has {existing_loans_count} active loans, indicating credit seeking behavior.</div>', unsafe_allow_html=True)
            drivers_found = True
            
        # Highlight positive flags if no high risk drivers, or for balance
        if credit_score >= 740:
            st.markdown('<div class="driver-good">✅ <b>Excellent Credit Rating:</b> Outstanding historical repayment habits.</div>', unsafe_allow_html=True)
            drivers_found = True
        if debt_to_income_ratio <= 0.25:
            st.markdown('<div class="driver-good">✅ <b>Minimal Debt Burden:</b> Very healthy debt-to-income profile.</div>', unsafe_allow_html=True)
            drivers_found = True
        if employment_years >= 6.0:
            st.markdown(f'<div class="driver-good">✅ <b>Established Employment:</b> {employment_years} years shows strong income stability.</div>', unsafe_allow_html=True)
            drivers_found = True
            
        if not drivers_found:
            st.markdown("All factors are within standard acceptable limits. Normal processing applies.")
            
    else:
        st.info("👈 Enter applicant values and click **Assess Applicant Risk Tiers** to predict.")
        
        # Display some default statistics/instructions
        st.markdown("""
        ### App Guidance & Instructions
        This application utilizes a **Random Forest binary classifier** trained on a real Kaggle loan default dataset (~255,000 records, nikhil1e9/loan-default), with risk tiers derived from the predicted default probability.
        
        #### How predictions are calculated:
        1. **Credit Score**: FICO ratings are highly correlated with creditworthiness.
        2. **DTI (Debt-To-Income)**: Measures monthly cashflow flexibility.
        3. **LTI (Loan-To-Income)**: Assesses the leverage size relative to the applicant's salary.
        4. **Employment Tenure**: Serves as a proxy for job stability and income consistency.
        5. **Existing Loans**: High numbers of active credit accounts show elevated financial leverage.
        """)

# Footer
render_footer()
