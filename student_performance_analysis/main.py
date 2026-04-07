import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import warnings
import os

warnings.filterwarnings('ignore')

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 70)
print("  ANALYSIS AND PREDICTION OF STUDENT ACADEMIC PERFORMANCE")
print("  Using Statistical Methods and Machine Learning")
print("=" * 70)

# =========================================================================
# 1. LOAD THE DATASET
# =========================================================================
print("\n" + "=" * 70)
print("STEP 1: LOADING THE DATASET")
print("=" * 70)

data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'student_performance.csv')
df = pd.read_csv(data_path)
print(f"\nDataset loaded successfully!")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumn names:\n{list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head().to_string())
print(f"\nData types:\n{df.dtypes}")

# =========================================================================
# 2. DATA CLEANING
# =========================================================================
print("\n" + "=" * 70)
print("STEP 2: DATA CLEANING")
print("=" * 70)

print(f"\nOriginal shape: {df.shape}")

# 2a. Drop irrelevant columns (StudentID, Name)
cols_to_drop = [c for c in ['StudentID', 'Name'] if c in df.columns]
df.drop(columns=cols_to_drop, inplace=True)
print(f"\nDropped irrelevant columns: {cols_to_drop}")

# 2b. Identify and consolidate duplicate/redundant columns
# StudyHoursPerWeek and Study Hours are related; keep StudyHoursPerWeek (weekly measure)
# AttendanceRate and Attendance (%) are related; keep AttendanceRate
print("\nConsolidating redundant columns:")
print("  - 'StudyHoursPerWeek' and 'Study Hours' -> keeping 'StudyHoursPerWeek'")
print("  - 'AttendanceRate' and 'Attendance (%)' -> keeping 'AttendanceRate'")

if 'Study Hours' in df.columns:
    df.drop(columns=['Study Hours'], inplace=True)
if 'Attendance (%)' in df.columns:
    df.drop(columns=['Attendance (%)'], inplace=True)

# 2c. Rename columns for consistency
df.rename(columns={
    'StudyHoursPerWeek': 'StudyHours',
    'AttendanceRate': 'Attendance',
    'PreviousGrade': 'PrevGrade',
    'ExtracurricularActivities': 'ExtraCurricular',
    'ParentalSupport': 'ParentSupport',
    'OnlineClassesTaken': 'OnlineClasses'
}, inplace=True)

if 'Online Classes Taken' in df.columns:
    df.rename(columns={'Online Classes Taken': 'OnlineClasses'}, inplace=True)

print(f"\nRenamed columns: {list(df.columns)}")

# 2d. Handle missing values
print(f"\nMissing values BEFORE handling:")
missing = df.isnull().sum()
print(missing[missing > 0].to_string())

total_missing = df.isnull().sum().sum()
print(f"\nTotal missing values: {total_missing}")

numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()

for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  Filled '{col}' missing values with median: {median_val}")

for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"  Filled '{col}' missing values with mode: {mode_val}")

# 2e. Remove outliers (Study Hours = -5, Attendance = 200)
print(f"\nChecking for outlier/invalid values...")
if 'StudyHours' in df.columns:
    invalid_study = df[df['StudyHours'] < 0]
    if len(invalid_study) > 0:
        print(f"  Found {len(invalid_study)} rows with negative StudyHours -> removing")
        df = df[df['StudyHours'] >= 0]

print(f"\nMissing values AFTER handling:")
missing_after = df.isnull().sum()
print(missing_after[missing_after > 0].to_string() if missing_after.sum() > 0 else "  None")
print(f"\nCleaned dataset shape: {df.shape}")

# =========================================================================
# 3. STATISTICAL ANALYSIS
# =========================================================================
print("\n" + "=" * 70)
print("STEP 3: STATISTICAL ANALYSIS")
print("=" * 70)

numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# 3a. Descriptive statistics
print("\n--- Descriptive Statistics ---")
desc_stats = df[numerical_cols].describe().T
desc_stats['median'] = df[numerical_cols].median()
desc_stats['std_dev'] = df[numerical_cols].std()
print(desc_stats[['mean', 'median', 'std_dev', 'min', 'max']].to_string())

# 3b. Histograms for key variables
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
key_vars = ['StudyHours', 'Attendance', 'FinalGrade']
colors = ['#3498db', '#2ecc71', '#e74c3c']

for i, (var, color) in enumerate(zip(key_vars, colors)):
    if var in df.columns:
        axes[i].hist(df[var].dropna(), bins=20, color=color, edgecolor='white', alpha=0.85)
        axes[i].set_title(f'Distribution of {var}', fontsize=13, fontweight='bold')
        axes[i].set_xlabel(var, fontsize=11)
        axes[i].set_ylabel('Frequency', fontsize=11)
        mean_val = df[var].mean()
        axes[i].axvline(mean_val, color='black', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.1f}')
        axes[i].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'histograms.png'), dpi=150, bbox_inches='tight')
plt.close()
print("\nHistograms saved -> output/histograms.png")

# 3c. Boxplots for key variables
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for i, (var, color) in enumerate(zip(key_vars, colors)):
    if var in df.columns:
        bp = axes[i].boxplot(df[var].dropna(), patch_artist=True,
                             boxprops=dict(facecolor=color, alpha=0.7),
                             medianprops=dict(color='black', linewidth=2))
        axes[i].set_title(f'Boxplot of {var}', fontsize=13, fontweight='bold')
        axes[i].set_ylabel(var, fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'boxplots.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Boxplots saved -> output/boxplots.png")

# 3d. Correlation matrix and heatmap
print("\n--- Correlation Matrix ---")
corr_matrix = df[numerical_cols].corr()
print(corr_matrix.to_string())

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0,
            fmt='.2f', linewidths=0.5, square=True,
            cbar_kws={'label': 'Correlation Coefficient'})
plt.title('Feature Correlation Heatmap', fontsize=15, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Correlation heatmap saved -> output/correlation_heatmap.png")

# 3e. Identify features most strongly correlated with FinalGrade
if 'FinalGrade' in corr_matrix.columns:
    print("\n--- Feature Correlation with FinalGrade ---")
    grade_corr = corr_matrix['FinalGrade'].drop('FinalGrade').sort_values(ascending=False)
    for feat, corr_val in grade_corr.items():
        strength = "Strong" if abs(corr_val) > 0.5 else "Moderate" if abs(corr_val) > 0.3 else "Weak"
        print(f"  {feat:25s} -> r = {corr_val:+.4f}  ({strength})")

# =========================================================================
# 4. HYPOTHESIS TESTING
# =========================================================================
print("\n" + "=" * 70)
print("STEP 4: HYPOTHESIS TESTING")
print("=" * 70)

print("\n--- T-Test: Effect of Study Hours on Final Grade ---")
print("\nNull Hypothesis (H0): Study Hours do NOT significantly affect FinalGrade.")
print("Alternative Hypothesis (H1): Study Hours significantly affect FinalGrade.")

median_study = df['StudyHours'].median()
high_study = df[df['StudyHours'] >= median_study]['FinalGrade']
low_study = df[df['StudyHours'] < median_study]['FinalGrade']

t_stat, p_value = stats.ttest_ind(high_study, low_study, equal_var=False)

print(f"\nMedian Study Hours (split point): {median_study}")
print(f"High Study group (>= median): n={len(high_study)}, mean FinalGrade={high_study.mean():.2f}")
print(f"Low Study group (< median):  n={len(low_study)}, mean FinalGrade={low_study.mean():.2f}")
print(f"\nT-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.6f}")

alpha = 0.05
if p_value < alpha:
    print(f"\nConclusion: REJECT the null hypothesis (p={p_value:.6f} < alpha={alpha})")
    print("Study Hours significantly affect FinalGrade.")
else:
    print(f"\nConclusion: FAIL TO REJECT the null hypothesis (p={p_value:.6f} >= alpha={alpha})")
    print("No statistically significant effect of Study Hours on FinalGrade found.")

# Additional: ANOVA for ParentalSupport effect
print("\n--- ANOVA: Effect of Parental Support on Final Grade ---")
print("\nNull Hypothesis (H0): Parental Support level has no effect on FinalGrade.")
print("Alternative Hypothesis (H1): At least one level differs significantly.")

if 'ParentSupport' in df.columns:
    groups = [group['FinalGrade'].values for name, group in df.groupby('ParentSupport')]
    f_stat, p_value_anova = stats.f_oneway(*groups)
    print(f"\nF-statistic: {f_stat:.4f}")
    print(f"P-value: {p_value_anova:.6f}")
    if p_value_anova < alpha:
        print(f"\nConclusion: REJECT H0 (p={p_value_anova:.6f} < alpha={alpha})")
        print("Parental Support significantly affects FinalGrade.")
    else:
        print(f"\nConclusion: FAIL TO REJECT H0 (p={p_value_anova:.6f} >= alpha={alpha})")
        print("No significant effect of Parental Support on FinalGrade.")

# =========================================================================
# 5. DATA PREPROCESSING FOR ML
# =========================================================================
print("\n" + "=" * 70)
print("STEP 5: DATA PREPROCESSING FOR ML")
print("=" * 70)

df_ml = df.copy()

# 5a. Encode categorical variables
le_dict = {}
for col in df_ml.select_dtypes(include=['object', 'bool']).columns:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))
    le_dict[col] = le
    print(f"  Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 5b. Define features and target
target = 'FinalGrade'
features = [c for c in df_ml.columns if c != target]

X = df_ml[features]
y = df_ml[target]

print(f"\nFeatures ({len(features)}): {features}")
print(f"Target: {target}")

# 5c. Standardize numerical features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
print("\nNumerical features standardized (mean=0, std=1)")

# 5d. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test set:  {X_test.shape[0]} samples")

# =========================================================================
# 6. MACHINE LEARNING MODELS
# =========================================================================
print("\n" + "=" * 70)
print("STEP 6: TRAINING MACHINE LEARNING MODELS")
print("=" * 70)

# Model 1: Linear Regression
print("\n--- Model 1: Linear Regression ---")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
print("Linear Regression model trained successfully.")

# Model 2: Random Forest Regressor
print("\n--- Model 2: Random Forest Regressor ---")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("Random Forest model trained successfully.")

# Save trained models, scaler, and encoders
print("\n--- Saving Models to disk ---")
joblib.dump(lr_model,  os.path.join(MODELS_DIR, 'linear_regression.pkl'))
joblib.dump(rf_model,  os.path.join(MODELS_DIR, 'random_forest.pkl'))
joblib.dump(scaler,    os.path.join(MODELS_DIR, 'scaler.pkl'))
joblib.dump(le_dict,   os.path.join(MODELS_DIR, 'label_encoders.pkl'))
joblib.dump(features,  os.path.join(MODELS_DIR, 'feature_names.pkl'))
print("  models/linear_regression.pkl  -> Linear Regression model")
print("  models/random_forest.pkl      -> Random Forest model")
print("  models/scaler.pkl             -> StandardScaler (for preprocessing new data)")
print("  models/label_encoders.pkl     -> LabelEncoders for categorical columns")
print("  models/feature_names.pkl      -> Ordered feature list required for prediction")

# =========================================================================
# 7. MODEL EVALUATION
# =========================================================================
print("\n" + "=" * 70)
print("STEP 7: MODEL EVALUATION")
print("=" * 70)

lr_r2 = r2_score(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)

rf_r2 = r2_score(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)

print("\n+---------------------------+----------------+----------------+")
print(f"| {'Metric':<25s} | {'Linear Reg':>14s} | {'Random Forest':>14s} |")
print("+---------------------------+----------------+----------------+")
print(f"| {'R-squared (R2)':25s} | {lr_r2:14.4f} | {rf_r2:14.4f} |")
print(f"| {'Mean Squared Error':25s} | {lr_mse:14.4f} | {rf_mse:14.4f} |")
print(f"| {'Root Mean Squared Error':25s} | {lr_rmse:14.4f} | {rf_rmse:14.4f} |")
print("+---------------------------+----------------+----------------+")

if rf_r2 > lr_r2:
    print(f"\nRandom Forest outperforms Linear Regression (R2: {rf_r2:.4f} vs {lr_r2:.4f})")
    best_model = "Random Forest"
else:
    print(f"\nLinear Regression outperforms Random Forest (R2: {lr_r2:.4f} vs {rf_r2:.4f})")
    best_model = "Linear Regression"

# Actual vs Predicted plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_test, lr_pred, alpha=0.5, color='#3498db', edgecolors='white', s=60)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual FinalGrade', fontsize=12)
axes[0].set_ylabel('Predicted FinalGrade', fontsize=12)
axes[0].set_title(f'Linear Regression\nR² = {lr_r2:.4f}', fontsize=13, fontweight='bold')

axes[1].scatter(y_test, rf_pred, alpha=0.5, color='#2ecc71', edgecolors='white', s=60)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1].set_xlabel('Actual FinalGrade', fontsize=12)
axes[1].set_ylabel('Predicted FinalGrade', fontsize=12)
axes[1].set_title(f'Random Forest\nR² = {rf_r2:.4f}', fontsize=13, fontweight='bold')

plt.suptitle('Actual vs Predicted Final Grade', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'actual_vs_predicted.png'), dpi=150, bbox_inches='tight')
plt.close()
print("\nActual vs Predicted plot saved -> output/actual_vs_predicted.png")

# Feature importance (Random Forest)
feature_imp = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(10, 6))
feature_imp.plot(kind='barh', color='#2ecc71', edgecolor='white')
plt.title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Feature importance plot saved -> output/feature_importance.png")

# Linear Regression coefficients
lr_coefs = pd.Series(lr_model.coef_, index=features).sort_values(ascending=True)
plt.figure(figsize=(10, 6))
colors_coef = ['#e74c3c' if c < 0 else '#3498db' for c in lr_coefs]
lr_coefs.plot(kind='barh', color=colors_coef, edgecolor='white')
plt.title('Linear Regression Coefficients', fontsize=14, fontweight='bold')
plt.xlabel('Coefficient Value', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.axvline(x=0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'lr_coefficients.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Linear Regression coefficients plot saved -> output/lr_coefficients.png")

# =========================================================================
# 8. INSIGHTS AND CONCLUSION
# =========================================================================
print("\n" + "=" * 70)
print("STEP 8: INSIGHTS AND CONCLUSION")
print("=" * 70)

print("\n--- Key Findings from Statistical Analysis ---")
print(f"\n1. Dataset: {df.shape[0]} students with {df.shape[1]} features after cleaning.")

if 'FinalGrade' in corr_matrix.columns:
    top_feature = grade_corr.index[0]
    top_corr = grade_corr.values[0]
    print(f"\n2. The feature most correlated with FinalGrade is '{top_feature}' (r={top_corr:.4f}).")

print(f"\n3. T-Test on Study Hours:")
print(f"   - Students with higher study hours (>= median) had a mean grade of {high_study.mean():.2f}")
print(f"   - Students with lower study hours (< median) had a mean grade of {low_study.mean():.2f}")
if p_value < 0.05:
    print(f"   - The difference is statistically significant (p={p_value:.6f})")
else:
    print(f"   - The difference is NOT statistically significant (p={p_value:.6f})")

print(f"\n4. Model Performance:")
print(f"   - Linear Regression: R² = {lr_r2:.4f}, RMSE = {lr_rmse:.4f}")
print(f"   - Random Forest:     R² = {rf_r2:.4f}, RMSE = {rf_rmse:.4f}")
print(f"   - Best model: {best_model}")

print(f"\n5. Top 3 Most Important Features (Random Forest):")
top3 = feature_imp.sort_values(ascending=False).head(3)
for rank, (feat, imp) in enumerate(top3.items(), 1):
    print(f"   {rank}. {feat} (importance: {imp:.4f})")

print("\n--- How Statistical Results Support the ML Model ---")
print("""
The statistical analysis provides a foundation for the ML predictions:

a) Correlation analysis identified which features have linear relationships
   with FinalGrade. These correlations inform Linear Regression performance,
   as it relies on linear feature-target relationships.

b) The hypothesis tests confirmed whether group differences (e.g., high vs
   low study hours) are statistically significant, validating that the
   features used in the ML models carry meaningful predictive signal.

c) Random Forest captures non-linear interactions between features that
   correlation analysis alone cannot detect. Its feature importance ranking
   complements the correlation analysis by revealing which features matter
   most in a non-linear context.

d) The relatively modest R² values suggest that student performance is
   influenced by factors beyond those captured in this dataset (e.g.,
   motivation, learning style, socioeconomic factors).
""")

print("=" * 70)
print("  ANALYSIS COMPLETE")
print("  Visualizations saved to 'output/':")
print("    - histograms.png")
print("    - boxplots.png")
print("    - correlation_heatmap.png")
print("    - actual_vs_predicted.png")
print("    - feature_importance.png")
print("    - lr_coefficients.png")
print()
print("  Trained models saved to 'models/':")
print("    - linear_regression.pkl  (Linear Regression)")
print("    - random_forest.pkl      (Random Forest Regressor)")
print("    - scaler.pkl             (StandardScaler)")
print("    - label_encoders.pkl     (LabelEncoders for categories)")
print("    - feature_names.pkl      (Feature order for predictions)")
print()
print("  Load a model later with:")
print("    import joblib")
print("    model  = joblib.load('models/random_forest.pkl')")
print("    scaler = joblib.load('models/scaler.pkl')")
print("=" * 70)
