# Titanic Analytics Pipeline

This module profiles, cleans, visualizes, models, and evaluates the classic Titanic dataset. The workflow is split into two cleanly separated steps sharing one committed offline CSV fallback:
1. `eda.py`: Performs profiling, missing value handling, exploratory analysis, and generates charts.
2. `modeling.py`: Reads the fallback dataset, splits it, builds preprocessing and modeling pipelines, tunes parameters, and runs a regression task.

---

## Part A — Data Profiling, Cleaning, and Story

### 1. Missing Value Rates and Decisions
- **`deck` (77.22% missing)**: Missing rate is extremely high. Imputing more than three-quarters of a column introduces significant artificial bias and dilutes any predictive signal. We chose to **drop** the column.
- **`age` (19.87% missing)**: Falls in the 5%–30% threshold. Imputation is reliable. We **imputed** missing values with the **median age (28.00)**.
- **`embarked` & `embark_town` (0.22% missing each)**: Falls below the 5% threshold. We **dropped rows** containing these missing values (2 rows dropped, reducing shape from 891 to 889).

### 2. Univariate Outlier & Skewness Analysis
- **Outliers (IQR Rule)**:
  - **`age`**: 65 outliers (7.31% of data) outside bounds $[2.50, 54.50]$.
  - **`fare`**: 114 outliers (12.82% of data) outside bounds $[-26.76, 65.66]$.
- **Skewness of `fare`**:
  - Mean: **32.10** | Median: **14.45** | Mode: **8.05**
  - Since **`mean > median > mode`**, the distribution of `fare` is heavily **right-skewed**. A small number of passengers paid exceptionally high fares, pulling the mean far to the right of the median.

### 3. Bivariate Survival Rates & Correlation Matrix
#### Survival Breakdown
- **Survival by Sex**: Females: **74.04%** | Males: **18.89%**
- **Survival by Pclass**: Class 1: **62.62%** | Class 2: **47.28%** | Class 3: **24.24%**
- **Survival by Sex & Pclass combined**:
  - Female in Class 1: **96.74%**
  - Female in Class 2: **92.11%**
  - Female in Class 3: **50.00%**
  - Male in Class 1: **36.89%**
  - Male in Class 2: **15.74%**
  - Male in Class 3: **13.54%**

#### 6×6 Correlation Matrix (Excluding derived flags `adult_male` and `alone`)
```
          survived    pclass       age     sibsp     parch      fare
survived  1.000000 -0.335549 -0.069822 -0.034040  0.083151  0.255290
pclass   -0.335549  1.000000 -0.336512  0.081656  0.016824 -0.548193
age      -0.069822 -0.336512  1.000000 -0.232543 -0.171485  0.093707
sibsp    -0.034040  0.081656 -0.232543  1.000000  0.414542  0.160887
parch     0.083151  0.016824 -0.171485  0.414542  1.000000  0.217532
fare      0.255290 -0.548193  0.093707  0.160887  0.217532  1.000000
```
#### Top 2 Strongest Off-Diagonal Correlations
1. **`fare` vs `pclass` (correlation = -0.5482)**: A strong negative correlation indicating that lower class numbers (e.g. Class 1) are strongly associated with higher ticket fares, which aligns with luxury accommodation pricing.
2. **`parch` vs `sibsp` (correlation = +0.4145)**: A moderate positive correlation showing that passengers traveling with parents/children were also likely to be traveling with siblings/spouses, reflecting family groups traveling together.

---

### 4. Multivariate Data Story (Charts in `charts/`)
- **Chart 1 (`03_data_story_1.png` - Survival Rate by Sex)**: Displays a major disparity in survival rates between genders. Females had a survival rate of over 74%, while males had under 19%. This strongly supports the "women and children first" evacuation protocol.
- **Chart 2 (`04_data_story_2.png` - Survival Rate by Passenger Class)**: Highlights socio-economic status as a key survival factor. Class 1 passengers had the highest survival rate (62.6%), which drops steadily down to Class 3 (24.2%), indicating that physical proximity to lifeboats and evacuation priority favored wealthier passengers.
- **Chart 3 (`05_data_story_3.png` - Age Distribution by Survival Status & Sex)**: A split violin plot showing survival distribution across ages. Male children (under 10) had much higher survival rates than adult males, while female survival was consistently high across almost all age groups, showing that age prioritized males but not females.
- **Chart 4 (`06_data_story_4.png` - Fare Distribution by Class and Survival)**: A boxplot showing that within classes (especially Class 1), survivors paid higher median fares. This suggests that sub-locations or cabin positioning (which cost more) within the same class played an additional role in survival.

---

## Part B — Predictive Modeling and Evaluation

### 1. Train/Test Stratified Split
- We split the dataset 80/20 into train/test splits.
- **Justification for Stratification**: The target class `survived` is imbalanced (~38% survived vs ~62% deceased). A simple random split could lead to a skewed target distribution in the test set. Stratification guarantees that the 38/62 split ratio is preserved across both splits, preventing bias and yielding realistic evaluations.

### 2. Preprocessing
- Preprocessing steps were implemented using scikit-learn's `ColumnTransformer`:
  - **Numeric features** (`pclass`, `age`, `sibsp`, `parch`, `fare`): Imputed with median and scaled using `StandardScaler`.
  - **Categorical features** (`sex`, `embarked`): Imputed with mode and encoded using `OneHotEncoder(drop='first')`.
- All steps were fit on the training split only and applied in transform-only mode to the test split to prevent data leakage.

### 3. Model Comparison Table

Below are the metrics for all models evaluated on the test split:

| Model / Pipeline | Classification Accuracy | Classification Precision | Classification Recall | Classification F1-Score | Classification AUC | Regression MAE | Regression RMSE | Regression $R^2$ | Regression Adjusted $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.8146 | 0.7966 | 0.6912 | 0.7402 | 0.8610 | — | — | — | — |
| **Decision Tree (depth=3)** | 0.8146 | 0.8182 | 0.6618 | 0.7317 | 0.8614 | — | — | — | — |
| **Random Forest (un-tuned)** | 0.8034 | 0.7619 | 0.7059 | 0.7328 | 0.8257 | — | — | — | — |
| **Linear Regression (predict fare)** | — | — | — | — | — | 21.10 | 41.70 | 0.3482 | 0.2965 |

---

### 4. Class Imbalance Handling Analysis (Random Forest)
- **Baseline**: Precision: **0.7619** | Recall: **0.7059** | F1: **0.7328**
- **Balanced Class Weights**: Precision: **0.7313** | Recall: **0.7206** | F1: **0.7259**
- **SMOTE Oversampling**: Precision: **0.7656** | Recall: **0.7206** | F1: **0.7424**
- **Conclusion**: **SMOTE** worked best. It improved the F1-score (0.7424 vs 0.7328) by boosting Recall to 72.06% (identifying more survivors) while maintaining a high Precision of 76.56%. Standard class weight balancing increased recall but suffered a significant drop in precision due to false positives.

### 5. Hyperparameter Tuning Results
- **GridSearchCV Best Parameters**: `{'max_depth': 10, 'max_features': 'sqrt', 'n_estimators': 100}`
- **Out-of-Bag (OOB) Score**: **0.8242** (the out-of-bag validation accuracy achieved during training).

### 6. Regression Side-task & Heteroscedasticity
- Linear regression was trained to predict `fare`.
- Metrics: MAE = **21.10** | RMSE = **41.70** | $R^2$ = **0.3482** | Adjusted $R^2$ = **0.2965**
- **Heteroscedasticity Conclusion**: The residual plot (`09_residuals.png`) displays a clear funnel shape (errors widen significantly as predicted fares increase). This demonstrates **heteroscedasticity**, indicating that the linear model's variance of residuals is non-constant. This is expected due to the right-skewed nature of fares, where higher prices exhibit larger prediction errors.

---

### 7. Deployment Recommendation
We recommend deploying the **Logistic Regression** pipeline for production. It achieves the highest classification F1-score (**0.7402**) and a high test accuracy of **81.46%** alongside an AUC of **0.8610**. While the Decision Tree offers slightly higher precision (81.82%), its recall is lower (66.18%), meaning it misses more survivors. Logistic Regression provides the most balanced precision-recall trade-off, handles multicollinearity cleanly due to features preprocessing, and offers a highly interpretable, lightweight, and low-latency solution.

---

## Saved Pipeline Verification

The best pipeline (incorporating preprocessing and the tuned estimator) is serialized using joblib:
- File path: `analytics/titanic_pipeline.joblib`

You can reload it and predict directly on raw, un-preprocessed data like so:
```python
import joblib
import pandas as pd

# Load pipeline
pipeline = joblib.load("analytics/titanic_pipeline.joblib")

# Raw inputs
raw_data = pd.DataFrame({
    'pclass': [3, 1],
    'sex': ['male', 'female'],
    'age': [22.0, 38.0],
    'sibsp': [1, 0],
    'parch': [0, 0],
    'fare': [7.25, 71.28],
    'embarked': ['S', 'C']
})

# Predict
predictions = pipeline.predict(raw_data)
print(predictions) # Output: [0, 1]
```
