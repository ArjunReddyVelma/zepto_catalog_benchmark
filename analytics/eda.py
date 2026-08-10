import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
CSV_PATH = os.path.join(BASE_DIR, "titanic.csv")

def profile_dataset(df):
    print("=" * 60)
    print("DATASET PROFILING")
    print("=" * 60)
    print(f"Shape of raw dataset: {df.shape}")
    print("\n--- DataFrame Info ---")
    df.info()
    print("\n--- Descriptive Statistics ---")
    print(df.describe(include='all'))
    
    print("\n--- Missing Values Percentage per Column ---")
    missing_pct = df.isnull().mean() * 100
    for col, pct in missing_pct.items():
        if pct > 0:
            print(f"{col}: {pct:.2f}% missing")
    return missing_pct

def handle_missing_values(df, missing_pct):
    print("\n" + "=" * 60)
    print("MISSING VALUE HANDLING")
    print("=" * 60)
    
    df_cleaned = df.copy()
    
    # 1. Columns with < 5% missing: Drop rows
    low_missing_cols = [col for col, pct in missing_pct.items() if 0 < pct < 5]
    if low_missing_cols:
        print(f"Dropping rows with missing values in: {low_missing_cols} (< 5% missing)")
        df_cleaned = df_cleaned.dropna(subset=low_missing_cols)
        
    # 2. Columns with 5% - 30% missing: Impute
    # Age has ~19.87% missing. Impute with median.
    if 'age' in df_cleaned.columns and 5 <= missing_pct['age'] <= 30:
        age_median = df_cleaned['age'].median()
        print(f"Imputing 'age' ({missing_pct['age']:.2f}% missing) with median: {age_median:.2f}")
        df_cleaned['age'] = df_cleaned['age'].fillna(age_median)
        
    # 3. Columns with > 30% missing: Drop or encode
    # Deck has ~77.2% missing. We decide to drop the column.
    if 'deck' in df_cleaned.columns and missing_pct['deck'] > 30:
        print(f"Dropping 'deck' column ({missing_pct['deck']:.2f}% missing) as it exceeds the 30% reliability threshold.")
        df_cleaned = df_cleaned.drop(columns=['deck'])
        
    print(f"Shape after missing value handling: {df_cleaned.shape}")
    return df_cleaned

def univariate_analysis(df):
    print("\n" + "=" * 60)
    print("UNIVARIATE ANALYSIS")
    print("=" * 60)
    
    # Outliers using IQR rule
    for col in ['age', 'fare']:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        print(f"IQR Outliers for '{col}':")
        print(f"  Q1: {q1:.2f}, Q3: {q3:.2f}, IQR: {iqr:.2f}")
        print(f"  Outlier bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"  Number of outliers: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
        
    # Skewness for Fare
    fare_mean = df['fare'].mean()
    fare_median = df['fare'].median()
    fare_mode = df['fare'].mode()[0]
    print(f"\nSkewness analysis for 'fare':")
    print(f"  Mean: {fare_mean:.2f}")
    print(f"  Median: {fare_median:.2f}")
    print(f"  Mode: {fare_mode:.2f}")
    
    if fare_mean > fare_median > fare_mode:
        print("  Distribution is RIGHT-SKEWED (mean > median > mode)")
    elif fare_mean < fare_median < fare_mode:
        print("  Distribution is LEFT-SKEWED (mean < median < mode)")
    else:
        print("  Distribution is roughly symmetric or follows a non-standard skewness ordering.")
        
    # Plotting univariate age & fare
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Age plots
    sns.histplot(df['age'], kde=True, ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title('Age Distribution (Histogram)')
    sns.boxplot(x=df['age'], ax=axes[0, 1], color='skyblue')
    axes[0, 1].set_title('Age Outliers (Box Plot)')
    
    # Fare plots
    sns.histplot(df['fare'], kde=True, ax=axes[1, 0], color='salmon')
    axes[1, 0].set_title('Fare Distribution (Histogram)')
    sns.boxplot(x=df['fare'], ax=axes[1, 1], color='salmon')
    axes[1, 1].set_title('Fare Outliers (Box Plot)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "01_univariate.png"), dpi=150)
    plt.close()
    print("Saved univariate plots to charts/01_univariate.png")

def bivariate_analysis(df):
    print("\n" + "=" * 60)
    print("BIVARIATE ANALYSIS")
    print("=" * 60)
    
    # Survival rate breakdowns
    # Sex
    sr_sex = df.groupby('sex')['survived'].mean()
    print("Survival rate by Sex:")
    for sex, rate in sr_sex.items():
        print(f"  {sex.capitalize()}: {rate*100:.2f}%")
        
    # Pclass
    sr_pclass = df.groupby('pclass')['survived'].mean()
    print("\nSurvival rate by Passenger Class (Pclass):")
    for pclass, rate in sr_pclass.items():
        print(f"  Class {pclass}: {rate*100:.2f}%")
        
    # Sex and Pclass combined
    sr_both = df.groupby(['sex', 'pclass'])['survived'].mean()
    print("\nSurvival rate by Sex and Pclass combined:")
    for (sex, pclass), rate in sr_both.items():
        print(f"  {sex.capitalize()} in Class {pclass}: {rate*100:.2f}%")
        
    # Correlation matrix on 6 numeric columns
    numeric_cols = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
    corr_matrix = df[numeric_cols].corr()
    
    print("\n6x6 Correlation Matrix:")
    print(corr_matrix)
    
    # Identify top 2 strongest off-diagonal correlations
    corr_unstacked = corr_matrix.abs().unstack()
    # Filter out self-correlation (index == column)
    corr_pairs = corr_unstacked[corr_unstacked.index.get_level_values(0) != corr_unstacked.index.get_level_values(1)]
    # Divide by 2 because matrix is symmetric, get top sorted pairs
    sorted_pairs = corr_pairs.sort_values(ascending=False)
    
    # Get the unique top 2 pairs (removing duplicates due to symmetry)
    unique_pairs = []
    seen = set()
    for idx, val in sorted_pairs.items():
        pair_set = tuple(sorted(idx))
        if pair_set not in seen:
            seen.add(pair_set)
            # Fetch signed correlation from original matrix
            signed_val = corr_matrix.loc[idx[0], idx[1]]
            unique_pairs.append((idx[0], idx[1], signed_val))
            if len(unique_pairs) == 2:
                break
                
    print("\nTop 2 Strongest Off-Diagonal Correlations:")
    for idx, (f1, f2, val) in enumerate(unique_pairs):
        print(f"  {idx+1}. {f1} vs {f2}: correlation = {val:.4f} (absolute = {abs(val):.4f})")
        
    # Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".3f", linewidths=0.5, square=True)
    plt.title('Correlation Matrix Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "02_correlation.png"), dpi=150)
    plt.close()
    print("Saved correlation heatmap to charts/02_correlation.png")

def produce_data_story(df):
    print("\n" + "=" * 60)
    print("PRODUCING DATA STORY CHARTS")
    print("=" * 60)
    
    sns.set_theme(style="whitegrid")
    
    # Chart 1: Barplot of survival rate by Sex
    plt.figure(figsize=(6, 4))
    sns.barplot(x='sex', y='survived', data=df, palette='muted', errorbar=None)
    plt.title('Survival Rate by Sex')
    plt.ylabel('Survival Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "03_data_story_1.png"), dpi=150)
    plt.close()
    
    # Chart 2: Barplot of survival rate by Pclass
    plt.figure(figsize=(6, 4))
    sns.barplot(x='pclass', y='survived', data=df, palette='deep', errorbar=None)
    plt.title('Survival Rate by Passenger Class')
    plt.ylabel('Survival Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "04_data_story_2.png"), dpi=150)
    plt.close()
    
    # Chart 3: Violinplot of Age distribution by Survival Status & Sex
    plt.figure(figsize=(8, 5))
    sns.violinplot(x='sex', y='age', hue='survived', data=df, split=True, palette='pastel')
    plt.title('Age Distribution by Survival Status and Sex')
    plt.xlabel('Sex')
    plt.ylabel('Age')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "05_data_story_3.png"), dpi=150)
    plt.close()
    
    # Chart 4: Boxplot of Fare by Pclass & Survival Status
    plt.figure(figsize=(8, 5))
    # We filter out extremely high fares for better visual resolution
    sns.boxplot(x='pclass', y='fare', hue='survived', data=df[df['fare'] < 150], palette='coolwarm')
    plt.title('Fare Distribution by Class and Survival (Fares < 150)')
    plt.xlabel('Passenger Class')
    plt.ylabel('Fare')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "06_data_story_4.png"), dpi=150)
    plt.close()
    
    print("Saved 4 data story charts to charts/03_data_story_1.png through charts/06_data_story_4.png")

def exploratory_scaling(df):
    print("\n" + "=" * 60)
    print("EXPLORATORY STANDARDIZATION SANITY CHECK")
    print("=" * 60)
    
    # Z-score standardization: z = (x - mean) / std
    for col in ['age', 'fare']:
        mean_before = df[col].mean()
        std_before = df[col].std()
        
        scaled_col = (df[col] - mean_before) / std_before
        
        mean_after = scaled_col.mean()
        std_after = scaled_col.std()
        
        print(f"Column '{col}':")
        print(f"  Before Scaling -> Mean: {mean_before:.6f}, Std: {std_before:.6f}")
        print(f"  After Scaling  -> Mean: {mean_after:.6f} (approx 0), Std: {std_after:.6f} (approx 1)")

def main():
    # Load raw dataset once
    print("Loading Titanic dataset from Seaborn...")
    df = sns.load_dataset('titanic')
    print(f"Dataset successfully loaded. Shape: {df.shape}")
    
    # Immediately save raw fallback CSV inside /analytics
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved raw offline fallback copy to '{CSV_PATH}'")
    
    # 1. Profiling
    missing_pct = profile_dataset(df)
    
    # 2. Missing Value Handling
    df_cleaned = handle_missing_values(df, missing_pct)
    
    # 3. Univariate Analysis
    univariate_analysis(df_cleaned)
    
    # 4. Bivariate Analysis
    bivariate_analysis(df_cleaned)
    
    # 5. Data Story Charts
    produce_data_story(df_cleaned)
    
    # 6. Exploratory Scaling check
    exploratory_scaling(df_cleaned)
    
    print("\nEDA Completed successfully.")

if __name__ == "__main__":
    main()
