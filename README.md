# risk-Strata

### What Lifestyle Factors Most Predict Chronic Disease Risk?

An end-to-end health analytics project analyzing 10,000 respondents modeled on the CDC Behavioral Risk Factor Surveillance System (BRFSS) 2022 to identify the lifestyle factors most predictive of chronic disease — combining SQL-based exploration, Python EDA, and machine learning.

---

## Dashboard Preview

![Disease Prevalence Overview](assets/01_disease_prevalence.png)
![Lifestyle Risk Factors](assets/02_lifestyle_risk_factors.png)
![BMI and Income Analysis](assets/03_bmi_income_analysis.png)
![Feature Importance](assets/05_feature_importance.png)

---

## Key Findings

| Finding | Detail |
|---------|--------|
| **Top predictor** | Age Group — risk rises from 8.4% (18–24) to 43.0% (65+) |
| **Most actionable factor** | Smoking — 44% higher chronic disease prevalence vs non-smokers |
| **BMI impact** | Obese II+ (BMI ≥ 35) individuals carry 77% higher risk than normal weight |
| **Physical activity** | Inactive individuals show 22% higher chronic disease prevalence |
| **Sleep** | Short sleepers (<6 hrs) show elevated risk across all three conditions |
| **Model performance** | Logistic Regression AUC: 0.703 \| Random Forest AUC: 0.693 |

---

## Dataset

| Attribute | Detail |
|-----------|--------|
| Source | Synthetic dataset modeled on CDC BRFSS 2022 variable distributions |
| Reference | https://www.cdc.gov/brfss/annual_data/annual_2022.html |
| Records | 10,000 respondents |
| Features | 19 variables — demographic, behavioral, and health outcome |
| Target | Chronic Disease (Heart Disease, Diabetes, or High Blood Pressure) |
| Prevalence | 24.1% chronic disease rate — consistent with CDC reported figures |

---

## Project Structure

```
risk-Strata/
├── assets/
│   ├── 01_disease_prevalence.png
│   ├── 02_lifestyle_risk_factors.png
│   ├── 03_bmi_income_analysis.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_feature_importance.png
│   ├── 06_model_evaluation.png
│   └── 07_supporting_insights.png
├── data/
│   └── brfss_synthetic.csv
├── CDC_BRFSS_Health_Analytics.ipynb 
├── generate_data.py                 
└── README.md
```

---

## Methodology

### 1. SQL Exploratory Analysis
Queried the dataset using SQLite to mirror real-world BI workflows — computing disease prevalence by age group, lifestyle factor risk comparisons, BMI category breakdowns, and income stratification.

### 2. Python EDA & Visualization
Built 7 analytical charts using Matplotlib and Seaborn covering disease prevalence trends, lifestyle risk factor comparisons, correlation analysis, and supporting behavioral insights.

### 3. Predictive Modeling
Trained two classifiers to predict chronic disease risk from lifestyle and demographic features:

| Model | AUC | Notes |
|-------|-----|-------|
| Logistic Regression | 0.703 | Better recall on positive class |
| Random Forest | 0.693 | Higher precision on positive class |

Both models consistently ranked **Age Group, BMI, and Physical Health Days** as the top three predictors.

---

## Tools & Technologies

| Tool | Usage |
|------|-------|
| Python | EDA, visualization, modeling |
| Pandas, NumPy | Data wrangling and feature engineering |
| Matplotlib, Seaborn | Statistical visualizations |
| scikit-learn | Logistic Regression, Random Forest, model evaluation |
| SQL (SQLite) | Exploratory data analysis and aggregation queries |