import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title
cells.append(nbf.v4.new_markdown_cell("""# CDC BRFSS Health Analytics
## What Lifestyle Factors Most Predict Chronic Disease Risk?

**Dataset:** Synthetic dataset modeled on CDC Behavioral Risk Factor Surveillance System (BRFSS) 2022 variable distributions  
**Reference:** https://www.cdc.gov/brfss/annual_data/annual_2022.html  
**Records:** 10,000 respondents | 19 features | Target: Chronic Disease (Heart Disease, Diabetes, or High BP)

---
### Project Structure
1. Data Loading & Preprocessing  
2. SQL-Based Exploratory Analysis  
3. Visualization & Insights  
4. Predictive Modeling (Logistic Regression + Random Forest)  
5. Key Findings
"""))

# Section 1
cells.append(nbf.v4.new_markdown_cell("## 1. Data Loading & Preprocessing"))
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import sqlite3
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#F8F9FA',
    'axes.grid': True, 'grid.color': 'white', 'grid.linewidth': 1.2,
    'axes.spines.top': False, 'axes.spines.right': False,
})
POS_COLOR = '#E84855'
NEG_COLOR = '#2E86AB'

df = pd.read_csv('data/brfss_synthetic.csv')
print(f"Dataset shape: {df.shape}")
df.head()"""))

cells.append(nbf.v4.new_code_cell("""# Data overview
print("=== Dataset Info ===")
print(f"Records: {len(df):,}")
print(f"Features: {df.shape[1]}")
print(f"\\n=== Chronic Disease Breakdown ===")
print(df[['Heart_Disease','Diabetes','High_BP','Chronic_Disease']].mean().mul(100).round(1).to_string())
print(f"\\n=== Missing Values ===")
print(df.isnull().sum().sum(), "missing values")
df.describe().round(2)"""))

# Section 2
cells.append(nbf.v4.new_markdown_cell("## 2. SQL-Based Exploratory Analysis\n\nUsing SQLite to query the dataset — mirrors real-world BI workflows where analysts query data warehouses directly."))
cells.append(nbf.v4.new_code_cell("""conn = sqlite3.connect(':memory:')
df.to_sql('brfss', conn, index=False, if_exists='replace')

# Query 1: Overall disease prevalence
prev = pd.read_sql(\"\"\"
    SELECT
        ROUND(AVG(Heart_Disease)*100,1)   AS Heart_Disease_Pct,
        ROUND(AVG(Diabetes)*100,1)        AS Diabetes_Pct,
        ROUND(AVG(High_BP)*100,1)         AS High_BP_Pct,
        ROUND(AVG(Chronic_Disease)*100,1) AS Any_Chronic_Pct
    FROM brfss
\"\"\", conn)
print("Overall Disease Prevalence (%)")
prev"""))

cells.append(nbf.v4.new_code_cell("""# Query 2: Risk by age group
age_risk = pd.read_sql(\"\"\"
    SELECT Age_Group,
           COUNT(*) AS Total,
           ROUND(AVG(Chronic_Disease)*100,1) AS Chronic_Pct,
           ROUND(AVG(Heart_Disease)*100,1)   AS HeartDisease_Pct,
           ROUND(AVG(Diabetes)*100,1)        AS Diabetes_Pct,
           ROUND(AVG(High_BP)*100,1)         AS HighBP_Pct
    FROM brfss
    GROUP BY Age_Group
    ORDER BY CASE Age_Group
        WHEN '18-24' THEN 1 WHEN '25-34' THEN 2 WHEN '35-44' THEN 3
        WHEN '45-54' THEN 4 WHEN '55-64' THEN 5 WHEN '65+' THEN 6 END
\"\"\", conn)
print("Chronic Disease Risk by Age Group")
age_risk"""))

cells.append(nbf.v4.new_code_cell("""# Query 3: Lifestyle risk factor comparison
lifestyle_risk = pd.read_sql(\"\"\"
    SELECT 'Smoker' AS Factor,
        ROUND(AVG(CASE WHEN Smoker=1 THEN Chronic_Disease END)*100,1) AS With_Factor,
        ROUND(AVG(CASE WHEN Smoker=0 THEN Chronic_Disease END)*100,1) AS Without_Factor
    FROM brfss
    UNION ALL
    SELECT 'Heavy Drinker',
        ROUND(AVG(CASE WHEN Heavy_Drinker=1 THEN Chronic_Disease END)*100,1),
        ROUND(AVG(CASE WHEN Heavy_Drinker=0 THEN Chronic_Disease END)*100,1)
    FROM brfss
    UNION ALL
    SELECT 'No Physical Activity',
        ROUND(AVG(CASE WHEN Physical_Activity=0 THEN Chronic_Disease END)*100,1),
        ROUND(AVG(CASE WHEN Physical_Activity=1 THEN Chronic_Disease END)*100,1)
    FROM brfss
    UNION ALL
    SELECT 'Short Sleep (<6h)',
        ROUND(AVG(CASE WHEN Sleep_Hours<6 THEN Chronic_Disease END)*100,1),
        ROUND(AVG(CASE WHEN Sleep_Hours>=6 THEN Chronic_Disease END)*100,1)
    FROM brfss
\"\"\", conn)
lifestyle_risk"""))

cells.append(nbf.v4.new_code_cell("""# Query 4: BMI vs chronic disease
bmi_risk = pd.read_sql(\"\"\"
    SELECT
        CASE WHEN BMI < 18.5 THEN 'Underweight'
             WHEN BMI < 25   THEN 'Normal'
             WHEN BMI < 30   THEN 'Overweight'
             WHEN BMI < 35   THEN 'Obese I'
             ELSE                  'Obese II+'
        END AS BMI_Category,
        ROUND(AVG(Chronic_Disease)*100,1) AS Chronic_Pct,
        COUNT(*) AS N
    FROM brfss
    GROUP BY BMI_Category
    ORDER BY MIN(BMI)
\"\"\", conn)
conn.close()
bmi_risk"""))

# Section 3
cells.append(nbf.v4.new_markdown_cell("## 3. Visualization & Insights"))
cells.append(nbf.v4.new_code_cell("""# Fig 1: Disease Prevalence
from IPython.display import Image
Image('assets/01_disease_prevalence.png')"""))

cells.append(nbf.v4.new_markdown_cell("""**Insight:** Chronic disease affects 24.1% of the population. High Blood Pressure is the most prevalent condition (13.1%), followed by Heart Disease (10.1%) and Diabetes (4.0%). Risk rises sharply after age 45 — prevalence jumps from 15.6% in the 35-44 group to 43.0% in the 65+ group."""))

cells.append(nbf.v4.new_code_cell("Image('assets/02_lifestyle_risk_factors.png')"))
cells.append(nbf.v4.new_markdown_cell("""**Insight:** Smoking is the single strongest lifestyle risk factor — smokers show 44% higher chronic disease prevalence (32.5%) vs non-smokers (22.5%). Physical inactivity and short sleep duration also show meaningful risk elevation."""))

cells.append(nbf.v4.new_code_cell("Image('assets/03_bmi_income_analysis.png')"))
cells.append(nbf.v4.new_markdown_cell("""**Insight:** Obese II+ individuals (BMI ≥ 35) show 77% higher chronic disease risk (33.4%) vs normal weight individuals (18.9%). Income shows a more nuanced pattern — the relationship between income and chronic disease is not strictly linear, suggesting confounding factors."""))

cells.append(nbf.v4.new_code_cell("Image('assets/04_correlation_heatmap.png')"))
cells.append(nbf.v4.new_markdown_cell("""**Insight:** Physical Health Days shows the strongest positive correlation with chronic disease. BMI and age show moderate positive correlations. Physical Activity is the strongest negative correlator — active individuals consistently show lower disease rates."""))

# Section 4
cells.append(nbf.v4.new_markdown_cell("## 4. Predictive Modeling"))
cells.append(nbf.v4.new_code_cell("""le = LabelEncoder()
df_ml = df.copy()
for col in ['Age_Group','Sex','Income','Education','Race']:
    df_ml[col] = le.fit_transform(df_ml[col])

features = ['Age_Group','Sex','BMI','Smoker','Heavy_Drinker','Physical_Activity',
            'Fruits_Daily','Veggies_Daily','Sleep_Hours','Mental_Health_Days',
            'Physical_Health_Days','Checkup_Last_Year','Income','Education']
feature_labels = ['Age Group','Sex','BMI','Smoker','Heavy Drinker','Physical Activity',
                  'Fruits Daily','Veggies Daily','Sleep Hours','Mental Health Days',
                  'Physical Health Days','Annual Checkup','Income','Education']

X, y = df_ml[features], df_ml['Chronic_Disease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_proba = lr.predict_proba(X_test_sc)[:,1]

rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_proba = rf.predict_proba(X_test)[:,1]

print(f"Logistic Regression AUC: {roc_auc_score(y_test, lr_proba):.3f}")
print(f"Random Forest AUC:       {roc_auc_score(y_test, rf_proba):.3f}")"""))

cells.append(nbf.v4.new_code_cell("Image('assets/05_feature_importance.png')"))
cells.append(nbf.v4.new_markdown_cell("""**Insight:** Both models agree on the top predictors — Age Group, BMI, and Physical Health Days are the dominant features. Smoking and Physical Activity consistently rank in the top half across both models."""))

cells.append(nbf.v4.new_code_cell("Image('assets/06_model_evaluation.png')"))
cells.append(nbf.v4.new_code_cell("Image('assets/07_supporting_insights.png')"))

# Section 5
cells.append(nbf.v4.new_markdown_cell("""## 5. Key Findings

| Finding | Detail |
|---------|--------|
| **Top predictor** | Age Group — risk rises from 8.4% (18-24) to 43.0% (65+) |
| **Most actionable lifestyle factor** | Smoking — 44% higher risk vs non-smokers |
| **BMI impact** | Obese II+ individuals carry 77% higher risk than normal weight |
| **Physical activity** | Inactive individuals show 22% higher chronic disease prevalence |
| **Sleep** | Short sleepers (<6 hrs) show elevated risk across all conditions |
| **Model performance** | Logistic Regression AUC: 0.703 | Random Forest AUC: 0.693 |

### Business Implications
- **Preventive intervention priority:** Smoking cessation and physical activity programs offer the highest ROI for chronic disease reduction
- **High-risk population:** Adults 55+ with high BMI and low physical activity represent the highest-risk segment for targeted health programs  
- **Data limitation:** Income showed weaker-than-expected correlation — likely due to confounding variables not captured in BRFSS (e.g. healthcare access, stress)
"""))

nb.cells = cells
import json
with open('/home/claude/health_project/CDC_BRFSS_Health_Analytics.ipynb', 'w') as f:
    json.dump(nbf.writes(nb), f)

# Write directly
with open('/home/claude/health_project/CDC_BRFSS_Health_Analytics.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook created")
