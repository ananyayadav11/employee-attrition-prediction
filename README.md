# Employee Attrition Risk Predictor

A machine learning web application that predicts employee attrition risk with 69.5% detection accuracy using Random Forest and SMOTE oversampling techniques.

## Live Demo
Try it here: [https://employee-attrition-prediction-2oargkvqxvffhfxrh7ytxo.streamlit.app/]

## 📊 Model Performance

| Metric | Score | Status |
|--------|-------|--------|
| Detection Rate (Recall) | 69.5% | ↑ 38% improvement |
| ROC-AUC Score | 0.788 | Strong |
| F1-Score (Class 1) | 0.54 | Balanced |
| Overall Accuracy | 81% | Good |

## 🎯 Problem Statement

Employee attrition is costly for organizations, with replacement costs averaging $100,000 per employee. This project addresses the challenge of identifying at-risk employees early to enable proactive retention strategies.

**Key Challenge:** Severe class imbalance (84% stayed vs 16% left)

## 💡 Solution Approach

1. **Data Preprocessing:** Handled missing values, encoded categorical variables, scaled numerical features
2. **Class Imbalance:** Applied SMOTE (Synthetic Minority Over-sampling Technique) to balance training data
3. **Model Selection:** Random Forest Classifier with 500 estimators
4. **Optimization:** Threshold tuning to maximize recall on attrition cases
5. **Deployment:** Interactive Streamlit web application

## 🛠️ Tech Stack

**Languages & Libraries:**
- Python 3.x
- Scikit-learn (Machine Learning)
- Pandas & NumPy (Data Processing)
- Streamlit (Web Framework)
- Imbalanced-learn (SMOTE)

**Deployment:**
- Streamlit Cloud
- GitHub

## 🔑 Key Features

- **Real-time Predictions:** Instant attrition risk assessment
- **Interactive Interface:** User-friendly input forms with sliders and dropdowns
- **Risk Analysis:** Identifies key factors contributing to attrition risk
- **Business Metrics:** Displays potential cost savings and ROI
- **Visual Feedback:** Color-coded risk levels (Low/Moderate/High)

## 💼 Business Impact

- **Detection Rate:** Identifies 70% of at-risk employees before they leave
- **Cost Savings:** $4.1M potential annual savings (based on $100K avg. replacement cost)
- **Early Intervention:** Enables proactive retention programs
- **Data-Driven Decisions:** Helps HR prioritize high-risk cases

## 📈 Top Factors Driving Attrition

1. Monthly Income
2. Age
3. Years at Company
4. Distance from Home
5. Job Satisfaction
6. Work-Life Balance
7. Overtime Frequency

## 🚀 How to Run Locally
```bash
# Clone repository
git clone https://github.com/YOUR-USERNAME/employee-attrition-predictor.git

# Navigate to directory
cd employee-attrition-predictor

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```
## 📂 Project Structure
```
├── app.py                    # Main Streamlit application
├── attrition_model.pkl       # Trained Random Forest model
├── scaler.pkl                # Feature scaler
├── encoder.pkl               # Categorical encoder
├── feature_info.pkl          # Feature metadata
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## 🎓 Learning Outcomes

- Handling imbalanced datasets with SMOTE
- Threshold optimization for business objectives
- End-to-end ML pipeline from training to deployment
- Building production-ready web applications
- Translating model metrics into business value
