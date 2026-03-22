import pandas as pd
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
from sklearn.metrics import (classification_report, roc_auc_score,
                             roc_curve, confusion_matrix, ConfusionMatrixDisplay)
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   '#F8F9FA',
    'axes.grid':        True,
    'grid.color':       'white',
    'grid.linewidth':   1.2,
    'font.family':      'DejaVu Sans',
    'axes.spines.top':  False,
    'axes.spines.right':False,
})
PALETTE   = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#9B5DE5']
POS_COLOR = '#E84855'
NEG_COLOR = '#2E86AB'

df = pd.read_csv('/home/claude/health_project/data/brfss_synthetic.csv')

# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 — SQL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
conn = sqlite3.connect(':memory:')
df.to_sql('brfss', conn, index=False, if_exists='replace')

sql_results = {}

sql_results['disease_prev'] = pd.read_sql("""
    SELECT
        ROUND(AVG(Heart_Disease)*100,1)  AS Heart_Disease_Pct,
        ROUND(AVG(Diabetes)*100,1)       AS Diabetes_Pct,
        ROUND(AVG(High_BP)*100,1)        AS High_BP_Pct,
        ROUND(AVG(Chronic_Disease)*100,1)AS Any_Chronic_Pct
    FROM brfss
""", conn)

sql_results['age_risk'] = pd.read_sql("""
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
        WHEN '45-54' THEN 4 WHEN '55-64' THEN 5 WHEN '65+' THEN 6
    END
""", conn)

sql_results['lifestyle_risk'] = pd.read_sql("""
    SELECT
        'Smoker'              AS Factor, ROUND(AVG(CASE WHEN Smoker=1 THEN Chronic_Disease END)*100,1) AS With_Factor,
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
    SELECT 'No Fruits Daily',
        ROUND(AVG(CASE WHEN Fruits_Daily=0 THEN Chronic_Disease END)*100,1),
        ROUND(AVG(CASE WHEN Fruits_Daily=1 THEN Chronic_Disease END)*100,1)
    FROM brfss
    UNION ALL
    SELECT 'No Veggies Daily',
        ROUND(AVG(CASE WHEN Veggies_Daily=0 THEN Chronic_Disease END)*100,1),
        ROUND(AVG(CASE WHEN Veggies_Daily=1 THEN Chronic_Disease END)*100,1)
    FROM brfss
    UNION ALL
    SELECT 'Short Sleep (<6h)',
        ROUND(AVG(CASE WHEN Sleep_Hours<6 THEN Chronic_Disease END)*100,1),
        ROUND(AVG(CASE WHEN Sleep_Hours>=6 THEN Chronic_Disease END)*100,1)
    FROM brfss
""", conn)

sql_results['income_risk'] = pd.read_sql("""
    SELECT Income,
           ROUND(AVG(Chronic_Disease)*100,1) AS Chronic_Pct,
           COUNT(*) AS N
    FROM brfss
    GROUP BY Income
    ORDER BY CASE Income
        WHEN '<$25K' THEN 1 WHEN '$25K-$50K' THEN 2
        WHEN '$50K-$75K' THEN 3 WHEN '>$75K' THEN 4
    END
""", conn)

sql_results['bmi_risk'] = pd.read_sql("""
    SELECT
        CASE
            WHEN BMI < 18.5 THEN 'Underweight (<18.5)'
            WHEN BMI < 25   THEN 'Normal (18.5-24.9)'
            WHEN BMI < 30   THEN 'Overweight (25-29.9)'
            WHEN BMI < 35   THEN 'Obese I (30-34.9)'
            ELSE                 'Obese II+ (35+)'
        END AS BMI_Category,
        ROUND(AVG(Chronic_Disease)*100,1) AS Chronic_Pct,
        COUNT(*) AS N
    FROM brfss
    GROUP BY BMI_Category
    ORDER BY MIN(BMI)
""", conn)

conn.close()
print("SQL queries complete")
for k, v in sql_results.items():
    print(f"\n-- {k} --")
    print(v.to_string())

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 — VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════

# ── FIG 1: Disease Prevalence Overview ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Chronic Disease Prevalence Overview', fontsize=16, fontweight='bold', y=1.02)

prev = sql_results['disease_prev'].T.reset_index()
prev.columns = ['Condition', 'Prevalence']
prev['Condition'] = ['Heart Disease', 'Diabetes', 'High Blood Pressure', 'Any Chronic Disease']
colors = [POS_COLOR if v > 20 else '#F4A261' if v > 10 else NEG_COLOR for v in prev['Prevalence']]
bars = axes[0].barh(prev['Condition'], prev['Prevalence'], color=colors, edgecolor='white', height=0.5)
for bar, val in zip(bars, prev['Prevalence']):
    axes[0].text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 f'{val}%', va='center', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Prevalence (%)', fontsize=11)
axes[0].set_title('Population Prevalence by Condition', fontsize=12, fontweight='bold')
axes[0].set_xlim(0, 35)

age_data = sql_results['age_risk']
axes[1].plot(age_data['Age_Group'], age_data['Chronic_Pct'],
             marker='o', color=POS_COLOR, linewidth=2.5, markersize=8, label='Any Chronic')
axes[1].plot(age_data['Age_Group'], age_data['HighBP_Pct'],
             marker='s', color='#F4A261', linewidth=2, markersize=7, linestyle='--', label='High BP')
axes[1].plot(age_data['Age_Group'], age_data['Diabetes_Pct'],
             marker='^', color=NEG_COLOR, linewidth=2, markersize=7, linestyle='--', label='Diabetes')
axes[1].plot(age_data['Age_Group'], age_data['HeartDisease_Pct'],
             marker='D', color='#3BB273', linewidth=2, markersize=7, linestyle='--', label='Heart Disease')
axes[1].set_xlabel('Age Group', fontsize=11)
axes[1].set_ylabel('Prevalence (%)', fontsize=11)
axes[1].set_title('Disease Prevalence by Age Group', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/01_disease_prevalence.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 1 saved")

# ── FIG 2: Lifestyle Risk Factor Comparison ──────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
lf = sql_results['lifestyle_risk']
x = np.arange(len(lf))
width = 0.38
b1 = ax.bar(x - width/2, lf['With_Factor'],  width, label='With Risk Factor',    color=POS_COLOR, alpha=0.88, edgecolor='white')
b2 = ax.bar(x + width/2, lf['Without_Factor'],width, label='Without Risk Factor', color=NEG_COLOR, alpha=0.88, edgecolor='white')
for bar in b1:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color=POS_COLOR)
for bar in b2:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, color=NEG_COLOR)
ax.set_xticks(x)
ax.set_xticklabels(lf['Factor'], fontsize=10)
ax.set_ylabel('Chronic Disease Prevalence (%)', fontsize=11)
ax.set_title('Chronic Disease Risk: With vs. Without Lifestyle Risk Factors', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_ylim(0, max(lf['With_Factor'].max(), lf['Without_Factor'].max()) + 8)
plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/02_lifestyle_risk_factors.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 2 saved")

# ── FIG 3: BMI & Income Analysis ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
bmi_data = sql_results['bmi_risk']
bar_colors = [NEG_COLOR if p < 20 else '#F4A261' if p < 30 else POS_COLOR for p in bmi_data['Chronic_Pct']]
bars = axes[0].bar(bmi_data['BMI_Category'], bmi_data['Chronic_Pct'],
                   color=bar_colors, edgecolor='white', width=0.6)
for bar, val in zip(bars, bmi_data['Chronic_Pct']):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                 f'{val}%', ha='center', fontsize=10, fontweight='bold')
axes[0].set_xlabel('BMI Category', fontsize=11)
axes[0].set_ylabel('Chronic Disease Prevalence (%)', fontsize=11)
axes[0].set_title('Chronic Disease Risk by BMI Category', fontsize=12, fontweight='bold')
axes[0].tick_params(axis='x', rotation=15)

inc_data = sql_results['income_risk']
bars2 = axes[1].bar(inc_data['Income'], inc_data['Chronic_Pct'],
                    color=[POS_COLOR, '#F4A261', NEG_COLOR, '#3BB273'],
                    edgecolor='white', width=0.5)
for bar, val in zip(bars2, inc_data['Chronic_Pct']):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                 f'{val}%', ha='center', fontsize=10, fontweight='bold')
axes[1].set_xlabel('Income Bracket', fontsize=11)
axes[1].set_ylabel('Chronic Disease Prevalence (%)', fontsize=11)
axes[1].set_title('Chronic Disease Risk by Income Bracket', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/03_bmi_income_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 3 saved")

# ── FIG 4: Correlation Heatmap ───────────────────────────────────────────
num_cols = ['BMI','Smoker','Heavy_Drinker','Physical_Activity','Fruits_Daily',
            'Veggies_Daily','Sleep_Hours','Mental_Health_Days','Physical_Health_Days',
            'Checkup_Last_Year','Heart_Disease','Diabetes','High_BP','Chronic_Disease']
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-0.6, vmax=0.6, ax=ax,
            linewidths=0.5, linecolor='white',
            annot_kws={'size': 8})
ax.set_title('Correlation Matrix — Lifestyle Factors & Chronic Disease', fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 4 saved")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 3 — ML MODELING
# ══════════════════════════════════════════════════════════════════════════
le = LabelEncoder()
df_ml = df.copy()
for col in ['Age_Group','Sex','Income','Education','Race']:
    df_ml[col] = le.fit_transform(df_ml[col])

features = ['Age_Group','Sex','BMI','Smoker','Heavy_Drinker','Physical_Activity',
            'Fruits_Daily','Veggies_Daily','Sleep_Hours','Mental_Health_Days',
            'Physical_Health_Days','Checkup_Last_Year','Income','Education']
feature_labels = ['Age Group','Sex','BMI','Smoker','Heavy Drinker','Physical Activity',
                  'Fruits Daily','Veggies Daily','Sleep Hours','Mental Health Days',
                  'Physical Health Days','Annual Checkup','Income','Education']

X = df_ml[features]
y = df_ml['Chronic_Disease']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_pred  = lr.predict(X_test_sc)
lr_proba = lr.predict_proba(X_test_sc)[:,1]
lr_auc   = roc_auc_score(y_test, lr_proba)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred  = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:,1]
rf_auc   = roc_auc_score(y_test, rf_proba)

print(f"\nLogistic Regression AUC: {lr_auc:.4f}")
print(f"Random Forest AUC:       {rf_auc:.4f}")
print("\nLogistic Regression Report:")
print(classification_report(y_test, lr_pred))
print("\nRandom Forest Report:")
print(classification_report(y_test, rf_pred))

# ── FIG 5: Feature Importance ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# LR coefficients
lr_coef = pd.Series(np.abs(lr.coef_[0]), index=feature_labels).sort_values(ascending=True)
colors_lr = [POS_COLOR if c > lr_coef.median() else NEG_COLOR for c in lr_coef]
lr_coef.plot(kind='barh', ax=axes[0], color=colors_lr, edgecolor='white')
axes[0].set_title('Logistic Regression\nFeature Importance (|Coefficient|)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('|Coefficient|', fontsize=11)
axes[0].axvline(lr_coef.median(), color='gray', linestyle='--', alpha=0.6)

# RF feature importance
rf_imp = pd.Series(rf.feature_importances_, index=feature_labels).sort_values(ascending=True)
colors_rf = [POS_COLOR if c > rf_imp.median() else NEG_COLOR for c in rf_imp]
rf_imp.plot(kind='barh', ax=axes[1], color=colors_rf, edgecolor='white')
axes[1].set_title('Random Forest\nFeature Importance (Gini)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Feature Importance', fontsize=11)
axes[1].axvline(rf_imp.median(), color='gray', linestyle='--', alpha=0.6)

plt.suptitle('Which Lifestyle Factors Most Predict Chronic Disease Risk?',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/05_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 5 saved")

# ── FIG 6: ROC Curves + Confusion Matrices ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ROC
for model_name, proba, color in [
    ('Logistic Regression', lr_proba, NEG_COLOR),
    ('Random Forest',       rf_proba, POS_COLOR)
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    axes[0].plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})', color=color, linewidth=2.5)
axes[0].plot([0,1],[0,1],'k--', alpha=0.4, label='Random Classifier')
axes[0].set_xlabel('False Positive Rate', fontsize=11)
axes[0].set_ylabel('True Positive Rate', fontsize=11)
axes[0].set_title('ROC Curves — Model Comparison', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=10)

# Confusion matrices
for ax, pred, title in [
    (axes[1], lr_pred, f'Logistic Regression\n(AUC={lr_auc:.3f})'),
    (axes[2], rf_pred, f'Random Forest\n(AUC={rf_auc:.3f})')
]:
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['No Chronic', 'Chronic'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(title, fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/06_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 6 saved")

# ── FIG 7: Key Insights Summary ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sleep hours distribution by chronic disease
df_sleep = df.groupby(['Sleep_Hours','Chronic_Disease']).size().unstack(fill_value=0)
df_sleep_pct = df_sleep.div(df_sleep.sum(axis=1), axis=0) * 100
df_sleep_pct[1].plot(kind='bar', ax=axes[0], color=POS_COLOR, alpha=0.85, edgecolor='white')
axes[0].set_xlabel('Sleep Hours', fontsize=11)
axes[0].set_ylabel('Chronic Disease Prevalence (%)', fontsize=11)
axes[0].set_title('Chronic Disease Risk by Sleep Duration', fontsize=12, fontweight='bold')
axes[0].tick_params(axis='x', rotation=0)
axes[0].axhline(df['Chronic_Disease'].mean()*100, color='gray', linestyle='--',
                alpha=0.7, label=f'Population avg ({df["Chronic_Disease"].mean()*100:.1f}%)')
axes[0].legend(fontsize=9)

# Mental health days distribution
axes[1].boxplot(
    [df[df['Chronic_Disease']==0]['Mental_Health_Days'],
     df[df['Chronic_Disease']==1]['Mental_Health_Days']],
    labels=['No Chronic Disease', 'Chronic Disease'],
    patch_artist=True,
    boxprops=dict(facecolor=NEG_COLOR, alpha=0.7),
    medianprops=dict(color='black', linewidth=2),
    widths=0.4
)
boxes = axes[1].patches
if len(boxes) >= 2:
    boxes[1].set_facecolor(POS_COLOR)
    boxes[1].set_alpha(0.7)
axes[1].set_ylabel('Mental Health Days (Poor)', fontsize=11)
axes[1].set_title('Mental Health Days vs Chronic Disease', fontsize=12, fontweight='bold')

plt.suptitle('Supporting Insights', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/home/claude/health_project/assets/07_supporting_insights.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 7 saved")

# ── Save key stats for README ─────────────────────────────────────────────
top_rf = rf_imp.sort_values(ascending=False).head(3)
print("\n--- KEY STATS FOR README ---")
print(f"Total records: {len(df):,}")
print(f"Chronic disease prevalence: {df['Chronic_Disease'].mean()*100:.1f}%")
print(f"LR AUC: {lr_auc:.3f}")
print(f"RF AUC: {rf_auc:.3f}")
print(f"Top 3 RF features: {list(top_rf.index)}")
smoker_risk = df[df['Smoker']==1]['Chronic_Disease'].mean()*100
nonsmoker_risk = df[df['Smoker']==0]['Chronic_Disease'].mean()*100
print(f"Smoker chronic risk: {smoker_risk:.1f}% vs non-smoker: {nonsmoker_risk:.1f}%")
inactive_risk = df[df['Physical_Activity']==0]['Chronic_Disease'].mean()*100
active_risk = df[df['Physical_Activity']==1]['Chronic_Disease'].mean()*100
print(f"Inactive chronic risk: {inactive_risk:.1f}% vs active: {active_risk:.1f}%")
low_income_risk = df[df['Income']=='<$25K']['Chronic_Disease'].mean()*100
high_income_risk = df[df['Income']=='>$75K']['Chronic_Disease'].mean()*100
print(f"Low income risk: {low_income_risk:.1f}% vs high income: {high_income_risk:.1f}%")
print("All figures saved to assets/")
