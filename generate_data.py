"""
Generates synthetic dataset based on CDC BRFSS 2022 variable distributions.
Reference: https://www.cdc.gov/brfss/annual_data/annual_2022.html
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 10000

age_groups = np.random.choice(
    ['18-24','25-34','35-44','45-54','55-64','65+'],
    N, p=[0.10, 0.16, 0.17, 0.18, 0.19, 0.20]
)
sex = np.random.choice(['Male','Female'], N, p=[0.48, 0.52])
bmi = np.clip(np.random.normal(28.5, 6.5, N), 15, 60).round(1)
smoker = np.random.choice([0,1], N, p=[0.84, 0.16])
heavy_drinker = np.random.choice([0,1], N, p=[0.93, 0.07])
physical_activity = np.random.choice([0,1], N, p=[0.25, 0.75])
fruits_daily = np.random.choice([0,1], N, p=[0.40, 0.60])
veggies_daily = np.random.choice([0,1], N, p=[0.30, 0.70])
sleep_hours = np.clip(np.random.normal(7.0, 1.5, N), 3, 12).round(0).astype(int)
mental_health_days = np.clip(np.random.exponential(4, N), 0, 30).round(0).astype(int)
physical_health_days = np.clip(np.random.exponential(3.5, N), 0, 30).round(0).astype(int)
checkup_last_year = np.random.choice([0,1], N, p=[0.25, 0.75])
income = np.random.choice(
    ['<$25K','$25K-$50K','$50K-$75K','>$75K'],
    N, p=[0.20, 0.25, 0.22, 0.33]
)
education = np.random.choice(
    ['No HS','HS Grad','Some College','College Grad'],
    N, p=[0.10, 0.28, 0.28, 0.34]
)
race = np.random.choice(
    ['White','Black','Hispanic','Asian','Other'],
    N, p=[0.60, 0.12, 0.16, 0.06, 0.06]
)

# Age group numeric for risk calculation
age_num = np.select(
    [age_groups == g for g in ['18-24','25-34','35-44','45-54','55-64','65+']],
    [1, 2, 3, 4, 5, 6]
)

# Disease risk scores — grounded in BRFSS epidemiological weights
def logistic(x): return 1 / (1 + np.exp(-x))

# Heart disease
hd_score = (-4.5
    + 0.45 * age_num
    + 0.35 * (sex == 'Male').astype(int)
    + 0.04 * np.clip(bmi - 25, 0, 20)
    + 0.60 * smoker
    + 0.20 * heavy_drinker
    - 0.25 * physical_activity
    + 0.15 * (sleep_hours < 6).astype(int)
    + 0.01 * mental_health_days
)
heart_disease = (np.random.uniform(0,1,N) < logistic(hd_score)).astype(int)

# Diabetes
db_score = (-5.0
    + 0.40 * age_num
    + 0.06 * np.clip(bmi - 25, 0, 25)
    + 0.30 * smoker
    - 0.30 * physical_activity
    - 0.15 * fruits_daily
    - 0.15 * veggies_daily
    + 0.20 * (sleep_hours < 6).astype(int)
    + 0.30 * (income == '<$25K').astype(int)
)
diabetes = (np.random.uniform(0,1,N) < logistic(db_score)).astype(int)

# High blood pressure
bp_score = (-3.8
    + 0.38 * age_num
    + 0.05 * np.clip(bmi - 25, 0, 20)
    + 0.40 * smoker
    + 0.30 * heavy_drinker
    - 0.20 * physical_activity
    + 0.25 * (sex == 'Male').astype(int)
    + 0.15 * (sleep_hours < 6).astype(int)
)
high_bp = (np.random.uniform(0,1,N) < logistic(bp_score)).astype(int)

# Chronic disease: any of heart disease, diabetes, high BP
chronic_disease = ((heart_disease + diabetes + high_bp) > 0).astype(int)

df = pd.DataFrame({
    'Age_Group': age_groups,
    'Sex': sex,
    'BMI': bmi,
    'Smoker': smoker,
    'Heavy_Drinker': heavy_drinker,
    'Physical_Activity': physical_activity,
    'Fruits_Daily': fruits_daily,
    'Veggies_Daily': veggies_daily,
    'Sleep_Hours': sleep_hours,
    'Mental_Health_Days': mental_health_days,
    'Physical_Health_Days': physical_health_days,
    'Checkup_Last_Year': checkup_last_year,
    'Income': income,
    'Education': education,
    'Race': race,
    'Heart_Disease': heart_disease,
    'Diabetes': diabetes,
    'High_BP': high_bp,
    'Chronic_Disease': chronic_disease
})

df.to_csv('/home/claude/health_project/data/brfss_synthetic.csv', index=False)
print(f"Generated {N} records")
print(df['Chronic_Disease'].value_counts(normalize=True).round(3))
print(df.head())
