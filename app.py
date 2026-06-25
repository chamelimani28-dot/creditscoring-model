import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Set browser page title and layout
st.set_page_config(page_title="Credit Scoring Dashboard", layout="wide")

st.title("📊 Credit Scoring & Classification Model Dashboard")
st.write("Upload your credit card dataset to train, evaluate, and compare Logistic Regression vs. Random Forest models in real-time.")

# 1. File Upload Section
uploaded_file = st.file_uploader("Choose your dataset CSV file", type=["csv"])

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(5))
    
    # Grid layout for user options
    col1, col2 = st.columns(2)
    
    with col1:
        target_col = st.selectbox(
            "Select your TARGET column:", 
            options=df.columns.tolist(),
            index=df.columns.get_loc("default.payment.next.month") if "default.payment.next.month" in df.columns else 0
        )
        
    with col2:
        available_cols = [col for col in df.columns if col != target_col]
        default_drop = ["ID"] if "ID" in available_cols else []
        cols_to_drop = st.multiselect(
            "Select identifier columns to drop (e.g., ID):", 
            options=available_cols,
            default=default_drop
        )

    # Initialize session state so models stay saved in memory for manual test predictions
    if 'trained_rf' not in st.session_state:
        st.session_state.trained_rf = None
        st.session_state.scaler = None
        st.session_state.feature_columns = None

    # Trigger model training via button click
    if st.button("🚀 Train and Evaluate Models", type="primary"):
        with st.spinner("Processing data and training machine learning models..."):
            
            # Setup features and target layout
            drop_list = [target_col] + cols_to_drop
            X = df.drop(columns=drop_list)
            y = df[target_col]
            
            # Robust data cleaning
            X = X.fillna(X.median(numeric_only=True))
            X = pd.get_dummies(X, drop_first=True)
            
            # Keep track of structural columns for predictions
            st.session_state.feature_columns = X.columns.tolist()
            
            # Split dataset
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Standard Scaling
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            st.session_state.scaler = scaler
            
            # Models configuration
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
            }
            
            # Display results in columns side-by-side
            res_col1, res_col2 = st.columns(2)
            
            for i, (name, model) in enumerate(models.items()):
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                proba = model.predict_proba(X_test_scaled)[:, 1]
                auc_score = roc_auc_score(y_test, proba)
                
                # Save the Random Forest model for the calculator block down below
                if name == "Random Forest":
                    st.session_state.trained_rf = model
                
                # Format classification report into a dictionary to build a clean web table
                report_dict = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report_dict).transpose().round(2)
                
                # Target specific display column
                current_col = res_col1 if i == 0 else res_col2
                
                with current_col:
                    st.markdown(f"### 🛠️ {name}")
                    st.metric(label="ROC-AUC Score", value=f"{auc_score:.4f}")
                    st.markdown("**Classification Report Table:**")
                    st.dataframe(report_df, use_container_width=True)
            
            st.success("🎉 Evaluation complete! Both models trained successfully.")

    # 2. Interactive Single Predictor Block (Shows up once models are trained)
    if st.session_state.trained_rf is not None:
        st.write("---")
        st.subheader("🔮 Single Customer Default Predictor (Random Forest Engine)")
        st.write("Modify the key parameters below to run a custom diagnostic on an individual client's risk assessment:")
        
        calc_col1, calc_col2, calc_col3 = st.columns(3)
        with calc_col1:
            limit_bal = st.number_input("Credit Limit Balance (LIMIT_BAL)", min_value=1000, value=50000, step=5000)
            age = st.slider("Customer Age", min_value=18, max_value=100, value=30)
        with calc_col2:
            pay_0 = st.slider("Repayment Status Sept (PAY_0)", min_value=-2, max_value=8, value=0)
            bill_amt1 = st.number_input("Last Bill Amount (BILL_AMT1)", value=12000)
        with calc_col3:
            pay_amt1 = st.number_input("Amount Paid Last Month (PAY_AMT1)", value=3000)
            
        if st.button("🔮 Check Risk Profile"):
            # Construct dummy entry row mimicking layout mapping parameters
            input_data = {}
            for col in st.session_state.feature_columns:
                input_data[col] = 0.0 # Default fallback
                
            # Populate our active mapped options
            if 'LIMIT_BAL' in input_data: input_data['LIMIT_BAL'] = float(limit_bal)
            if 'AGE' in input_data: input_data['AGE'] = float(age)
            if 'PAY_0' in input_data: input_data['PAY_0'] = float(pay_0)
            if 'BILL_AMT1' in input_data: input_data['BILL_AMT1'] = float(bill_amt1)
            if 'PAY_AMT1' in input_data: input_data['PAY_AMT1'] = float(pay_amt1)
            
            input_df = pd.DataFrame([input_data])
            input_scaled = st.session_state.scaler.transform(input_df)
            
            pred = st.session_state.trained_rf.predict(input_scaled)[0]
            risk_prob = st.session_state.trained_rf.predict_proba(input_scaled)[0][1]
            
            if pred == 1:
                st.error(f"🚨 High Risk Detected: This customer is highly likely to DEFAULT. (Risk Probability: {risk_prob*100:.2f}%)")
            else:
                st.success(f"✅ Safe Profile: This customer is expected to pay on time. (Risk Probability: {risk_prob*100:.2f}%)")
else:
    st.info("💡 Please upload a `.csv` format dataset file to spin up the automated pipeline analytics.")