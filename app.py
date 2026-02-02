import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👔",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .risk-high {
        color: #ff4b4b;
        font-size: 2rem;
        font-weight: bold;
    }
    .risk-low {
        color: #00cc00;
        font-size: 2rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and data
@st.cache_resource
def load_models():
    try:
        with open('attrition_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        with open('feature_info.pkl', 'rb') as f:
            feature_info = pickle.load(f)
        return model, scaler, encoder, feature_info
    except FileNotFoundError:
        st.error("❌ Model files not found. Please ensure all .pkl files are in the same directory.")
        return None, None, None, None

model, scaler, encoder, feature_info = load_models()

# Header
st.markdown('<p class="main-header">👔 Employee Attrition Risk Predictor</p>', unsafe_allow_html=True)
st.markdown("### Predict employee attrition risk with **69.5% detection accuracy**")

# Sidebar - Model Performance
st.sidebar.header("📊 Model Performance")
st.sidebar.metric("Detection Rate", "69.5%", "↑ 38% improvement")
st.sidebar.metric("ROC-AUC Score", "0.788", "Strong")
st.sidebar.metric("F1-Score (Class 1)", "0.54", "Balanced")
st.sidebar.markdown("---")
st.sidebar.markdown("**Business Impact:**")
st.sidebar.success("💰 $4.1M potential annual savings")
st.sidebar.markdown("---")
st.sidebar.info("**Tech Stack:**\nPython | Scikit-learn | SMOTE | Random Forest")

# Main content
if model is not None:
    tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📈 Model Insights", "ℹ️ About"])
    
    with tab1:
        st.markdown("## Enter Employee Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 👤 Personal Info")
            age = st.slider("Age", 18, 65, 30, help="Employee's current age")
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
            distance_from_home = st.slider("Distance from Home (km)", 1, 50, 10)
            
        with col2:
            st.markdown("#### 💼 Job Details")
            job_role = st.selectbox("Job Role", [
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative", "Manager",
                "Sales Representative", "Research Director", "Human Resources"
            ])
            department = st.selectbox("Department", [
                "Sales", "Research & Development", "Human Resources"
            ])
            job_level = st.slider("Job Level", 1, 5, 2, help="1=Entry, 5=Executive")
            monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=100)
            years_at_company = st.slider("Years at Company", 0, 40, 5)
            years_in_current_role = st.slider("Years in Current Role", 0, 20, 2)
            years_with_curr_manager = st.slider("Years with Current Manager", 0, 20, 2)
            
        with col3:
            st.markdown("#### 😊 Satisfaction Metrics")
            job_satisfaction = st.select_slider("Job Satisfaction", 
                                               options=[1, 2, 3, 4],
                                               value=3,
                                               help="1=Low, 4=Very High")
            environment_satisfaction = st.select_slider("Environment Satisfaction",
                                                       options=[1, 2, 3, 4],
                                                       value=3)
            relationship_satisfaction = st.select_slider("Relationship Satisfaction",
                                                        options=[1, 2, 3, 4],
                                                        value=3)
            work_life_balance = st.select_slider("Work-Life Balance",
                                                options=[1, 2, 3, 4],
                                                value=3)
            job_involvement = st.select_slider("Job Involvement",
                                              options=[1, 2, 3, 4],
                                              value=3)
            
            st.markdown("#### 📋 Other Details")
            business_travel = st.selectbox("Business Travel", 
                                          ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
            overtime = st.radio("Overtime", ["No", "Yes"], horizontal=True)
            education = st.select_slider("Education Level",
                                        options=[1, 2, 3, 4, 5],
                                        value=3,
                                        help="1=Below College, 5=Doctor")
            education_field = st.selectbox("Education Field", [
                "Life Sciences", "Medical", "Marketing", "Technical Degree",
                "Human Resources", "Other"
            ])
        
        st.markdown("---")
        
        # Additional fields in expandable section
        with st.expander("➕ Additional Information (Optional)"):
            col4, col5 = st.columns(2)
            with col4:
                daily_rate = st.number_input("Daily Rate ($)", 100, 1500, 800)
                hourly_rate = st.number_input("Hourly Rate ($)", 30, 100, 65)
                monthly_rate = st.number_input("Monthly Rate ($)", 2000, 30000, 14000)
                num_companies_worked = st.slider("Number of Companies Worked", 0, 10, 2)
                total_working_years = st.slider("Total Working Years", 0, 40, 10)
            with col5:
                percent_salary_hike = st.slider("Last Salary Hike (%)", 10, 25, 15)
                performance_rating = st.select_slider("Performance Rating", options=[3, 4], value=3)
                stock_option_level = st.select_slider("Stock Option Level", options=[0, 1, 2, 3], value=0)
                training_times_last_year = st.slider("Training Times Last Year", 0, 6, 2)
                years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 2)
        
        st.markdown("---")
        
        # Predict button
        if st.button("🔮 Predict Attrition Risk", type="primary", use_container_width=True):
            # Prepare input data
            input_data = {
                'BusinessTravel': business_travel,
                'Department': department,
                'EducationField': education_field,
                'Gender': gender,
                'JobRole': job_role,
                'MaritalStatus': marital_status,
                'Age': age,
                'DailyRate': daily_rate,
                'DistanceFromHome': distance_from_home,
                'Education': education,
                'EnvironmentSatisfaction': environment_satisfaction,
                'HourlyRate': hourly_rate,
                'JobInvolvement': job_involvement,
                'JobLevel': job_level,
                'JobSatisfaction': job_satisfaction,
                'MonthlyIncome': monthly_income,
                'MonthlyRate': monthly_rate,
                'NumCompaniesWorked': num_companies_worked,
                'OverTime': 1 if overtime == "Yes" else 0,
                'PercentSalaryHike': percent_salary_hike,
                'PerformanceRating': performance_rating,
                'RelationshipSatisfaction': relationship_satisfaction,
                'StockOptionLevel': stock_option_level,
                'TotalWorkingYears': total_working_years,
                'TrainingTimesLastYear': training_times_last_year,
                'WorkLifeBalance': work_life_balance,
                'YearsAtCompany': years_at_company,
                'YearsInCurrentRole': years_in_current_role,
                'YearsSinceLastPromotion': years_since_last_promotion,
                'YearsWithCurrManager': years_with_curr_manager
            }
            
            # Create DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Separate categorical and numerical features
            cat_features = input_df[['BusinessTravel', 'Department', 'EducationField', 
                                     'Gender', 'JobRole', 'MaritalStatus']]
            num_features = input_df.drop(['BusinessTravel', 'Department', 'EducationField',
                                         'Gender', 'JobRole', 'MaritalStatus'], axis=1)
            
            # Encode categorical features
            cat_encoded = encoder.transform(cat_features)
            cat_encoded_df = pd.DataFrame(cat_encoded)
            
            # Combine features
            X_combined = pd.concat([cat_encoded_df, num_features.reset_index(drop=True)], axis=1)
            
            # Scale features
            X_scaled = scaler.transform(X_combined.values)
            
            # Make prediction
            prediction_proba = model.predict_proba(X_scaled)[0]
            attrition_probability = prediction_proba[1] * 100
            
            # Determine risk level
            if attrition_probability >= 60:
                risk_level = "🔴 HIGH RISK"
                risk_color = "risk-high"
                recommendation = "⚠️ **Immediate action required!** Consider retention interventions such as career development discussions, workload review, or compensation adjustment."
            elif attrition_probability >= 40:
                risk_level = "🟡 MODERATE RISK"
                risk_color = "risk-high"
                recommendation = "⚡ **Monitor closely.** Schedule regular check-ins and discuss career goals and satisfaction levels."
            else:
                risk_level = "🟢 LOW RISK"
                risk_color = "risk-low"
                recommendation = "✅ **Employee appears stable.** Continue regular engagement and maintain positive work environment."
            
            # Display results
            st.markdown("---")
            st.markdown("## 📊 Prediction Results")
            
            result_col1, result_col2, result_col3 = st.columns([1, 2, 1])
            
            with result_col2:
                st.markdown(f'<p class="{risk_color}">{risk_level}</p>', unsafe_allow_html=True)
                st.markdown(f"### Attrition Probability: **{attrition_probability:.1f}%**")
                
                # Progress bar
                if attrition_probability >= 60:
                    bar_color = "red"
                elif attrition_probability >= 40:
                    bar_color = "orange"
                else:
                    bar_color = "green"
                
                st.markdown(f"""
                    <div style="background-color: #f0f2f6; border-radius: 10px; padding: 10px;">
                        <div style="background-color: {bar_color}; width: {attrition_probability}%; 
                                    height: 30px; border-radius: 5px; transition: width 0.5s;"></div>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown("---")
                st.info(recommendation)
            
            # Risk factors analysis
            st.markdown("### 🔍 Key Risk Factors")
            
            risk_factors = []
            if distance_from_home > 20:
                risk_factors.append(("Long commute distance", "🚗", "High"))
            if job_satisfaction <= 2:
                risk_factors.append(("Low job satisfaction", "😟", "High"))
            if work_life_balance <= 2:
                risk_factors.append(("Poor work-life balance", "⚖️", "High"))
            if overtime == "Yes":
                risk_factors.append(("Frequent overtime", "⏰", "Medium"))
            if years_since_last_promotion > 5:
                risk_factors.append(("No recent promotion", "📊", "Medium"))
            if monthly_income < 3000:
                risk_factors.append(("Below average income", "💰", "Medium"))
            
            if risk_factors:
                factor_col1, factor_col2 = st.columns(2)
                for i, (factor, emoji, severity) in enumerate(risk_factors):
                    if i % 2 == 0:
                        with factor_col1:
                            st.warning(f"{emoji} **{factor}** ({severity} impact)")
                    else:
                        with factor_col2:
                            st.warning(f"{emoji} **{factor}** ({severity} impact)")
            else:
                st.success("✅ No major risk factors identified!")
    
    with tab2:
        st.markdown("## 📈 Model Performance Insights")
        
        # Metrics
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Overall Accuracy", "81%", "")
        metric_col2.metric("Attrition Recall", "69.5%", "+38%")
        metric_col3.metric("ROC-AUC", "0.788", "Strong")
        metric_col4.metric("F1-Score", "0.54", "Balanced")
        
        st.markdown("---")
        
        # Feature importance (mock data - replace with actual if you save it)
        st.markdown("### 🎯 Top Factors Influencing Attrition")
        
        feature_importance_data = {
            'Feature': ['Monthly Income', 'Age', 'Years at Company', 'Distance From Home', 
                       'Total Working Years', 'Job Level', 'Years Since Last Promotion'],
            'Importance': [0.18, 0.15, 0.12, 0.10, 0.09, 0.08, 0.07]
        }
        
        fig = px.bar(feature_importance_data, x='Importance', y='Feature', 
                     orientation='h', 
                     title='Feature Importance for Attrition Prediction',
                     color='Importance',
                     color_continuous_scale='Viridis')
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Confusion Matrix (mock visualization)
        st.markdown("### 📊 Model Confusion Matrix")
        
        col1, col2 = st.columns(2)
        
        with col1:
            confusion_data = pd.DataFrame({
                'Predicted No': [257, 18],
                'Predicted Yes': [52, 41]
            }, index=['Actual No', 'Actual Yes'])
            
            st.dataframe(confusion_data, use_container_width=True)
        
        with col2:
            st.markdown("**Key Metrics:**")
            st.markdown("- True Negatives: 257")
            st.markdown("- True Positives: 41")
            st.markdown("- False Positives: 52")
            st.markdown("- False Negatives: 18")
            st.markdown("- **Detection Rate: 69.5%**")
    
    with tab3:
        st.markdown("## ℹ️ About This Project")
        
        st.markdown("""
        ### 🎯 Project Overview
        
        This Employee Attrition Prediction system uses machine learning to identify employees 
        at risk of leaving the company. The model was trained on historical HR data and 
        achieves a **69.5% detection rate** for at-risk employees.
        
        ### 🔬 Technical Approach
        
        - **Algorithm:** Random Forest Classifier with 500 trees
        - **Class Imbalance Handling:** SMOTE (Synthetic Minority Over-sampling Technique)
        - **Optimization:** Threshold tuning to maximize recall
        - **Feature Engineering:** One-hot encoding for categorical variables, MinMax scaling for numerical
        
        ### 💼 Business Impact
        
        - **Detection Rate:** 69.5% of at-risk employees identified
        - **Potential Savings:** $4.1M annually through early intervention
        - **Cost per Departure:** $100,000 (industry average)
        - **ROI:** Early identification enables targeted retention programs
        
        ### 🛠️ Tech Stack
        
        - Python 3.x
        - Scikit-learn
        - Imbalanced-learn (SMOTE)
        - Streamlit
        - Pandas & NumPy
        - Plotly
        
        ### 👨‍💻 Developer
        
        Created as part of a data science portfolio for international internship applications.
        
        ### 📫 Contact
        
        [Add your GitHub/LinkedIn/Email here]
        """)
        
        st.markdown("---")
        st.markdown("*Last updated: February 2026*")

else:
    st.error("Failed to load model files. Please check if all required .pkl files are present.")

