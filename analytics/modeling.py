import os
import joblib
import pandas as pd
import numpy as np

# Ensure matplotlib runs headless
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc, mean_absolute_error, mean_squared_error, r2_score
)
from imblearn.over_sampling import SMOTE

# Set paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
CSV_PATH = os.path.join(BASE_DIR, "titanic.csv")
MODEL_PATH = os.path.join(BASE_DIR, "titanic_pipeline.joblib")

def load_and_clean():
    """Loads raw titanic CSV and performs initial cleaning matching EDA."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Offline fallback CSV not found at {CSV_PATH}. Run eda.py first.")
        
    df = pd.read_csv(CSV_PATH)
    # Drop rows with low missing rates (< 5%) in embarked/embark_town
    df_cleaned = df.dropna(subset=['embarked', 'embark_town']).copy()
    # Drop deck column (too high missing rate)
    df_cleaned = df_cleaned.drop(columns=['deck'], errors='ignore')
    return df_cleaned

def classification_pipeline(df):
    print("=" * 60)
    print("CLASSIFICATION PREDICTIVE MODELING")
    print("=" * 60)
    
    # 1. Select features and target
    # Categorical: sex, embarked
    # Numeric: pclass, age, sibsp, parch, fare
    X = df[['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']]
    y = df['survived']
    
    # 2. Stratified Train/Test Split
    # Stratification is key since we have an imbalanced dataset: ~38% survived, ~62% deceased.
    # It ensures the target proportions are identical in training and testing folds.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Train survival rate: {y_train.mean()*100:.2f}%")
    print(f"Test survival rate: {y_test.mean()*100:.2f}%")
    
    # 3. Define Preprocessing Pipeline
    num_features = ['pclass', 'age', 'sibsp', 'parch', 'fare']
    cat_features = ['sex', 'embarked']
    
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first')) # drop='first' avoids collinearity
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ])
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, oob_score=True)
    }
    
    results = {}
    plt.figure(figsize=(8, 6))
    
    # Train and evaluate models
    for name, clf in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        # Fit on training data ONLY
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else [0]*len(y_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        # ROC/AUC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        results[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': roc_auc,
            'cm': cm,
            'pipeline': pipeline
        }
        
        # Plot ROC curve
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
        
        print(f"\n--- {name} Results ---")
        print(f"Confusion Matrix:\n{cm}")
        print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, AUC: {roc_auc:.4f}")
        
        # Special Task: Visualize Decision Tree
        if name == 'Decision Tree':
            plt.figure(figsize=(15, 10))
            # Get feature names after one-hot encoding
            # We fit preprocessor separately to extract feature names
            preprocessor.fit(X_train)
            onehot_cols = list(preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_features))
            feature_names = num_features + onehot_cols
            
            plot_tree(
                clf, 
                feature_names=feature_names, 
                class_names=['Deceased', 'Survived'], 
                filled=True, 
                rounded=True, 
                fontsize=10
            )
            plt.title("Decision Tree Visualization (Max Depth = 3)")
            plt.savefig(os.path.join(CHARTS_DIR, "07_decision_tree.png"), dpi=200)
            plt.close()
            print("Saved Decision Tree visualization to charts/07_decision_tree.png")
            
    # Save ROC curves comparison
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Comparison')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "08_roc_curves.png"), dpi=150)
    plt.close()
    print("Saved ROC Curves plot to charts/08_roc_curves.png")
    
    return X_train, X_test, y_train, y_test, preprocessor, results

def imbalance_handling_comparison(X_train, X_test, y_train, y_test, preprocessor):
    print("\n" + "=" * 60)
    print("CLASS IMBALANCE HANDLING COMPARISON (Random Forest)")
    print("=" * 60)
    
    # Class balance details
    n_not_survived = (y_train == 0).sum()
    n_survived = (y_train == 1).sum()
    print(f"Training Class Balance: Deceased: {n_not_survived} ({n_not_survived/len(y_train)*100:.2f}%), Survived: {n_survived} ({n_survived/len(y_train)*100:.2f}%)")
    
    # Preprocess training and testing features first
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    
    # Define the three imbalance handling methods on Random Forest
    rf_variants = {
        'Baseline (No handling)': RandomForestClassifier(random_state=42),
        'Class Weight Balanced': RandomForestClassifier(class_weight='balanced', random_state=42),
        'SMOTE Oversampling': RandomForestClassifier(random_state=42)
    }
    
    imb_results = {}
    
    for name, rf in rf_variants.items():
        if name == 'SMOTE Oversampling':
            # Apply SMOTE only on training fold
            smote = SMOTE(random_state=42)
            X_train_res, y_train_res = smote.fit_resample(X_train_proc, y_train)
            rf.fit(X_train_res, y_train_res)
        else:
            rf.fit(X_train_proc, y_train)
            
        y_pred = rf.predict(X_test_proc)
        
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        imb_results[name] = {
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
        
        print(f"{name}:")
        print(f"  Precision: {prec:.4f}, Recall: {rec:.4f}, F1 Score: {f1:.4f}")
        
    return imb_results

def hyperparameter_tuning(X_train, y_train, preprocessor):
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING (Random Forest)")
    print("=" * 60)
    
    # Build complete pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42, oob_score=True))
    ])
    
    # Parameter grid for Random Forest
    param_grid = {
        'classifier__n_estimators': [50, 100, 200],
        'classifier__max_depth': [5, 10, None],
        'classifier__max_features': ['sqrt', 'log2']
    }
    
    # Search F1 score
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    best_clf = best_pipeline.named_steps['classifier']
    
    print("GridSearchCV Completed.")
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV F1-Score: {grid_search.best_score_:.4f}")
    # Report OOB score
    print(f"Out-of-Bag (OOB) Score: {best_clf.oob_score_:.4f}")
    
    return best_pipeline

def regression_side_task(df):
    print("\n" + "=" * 60)
    print("REGRESSION SIDE-TASK (Predict Fare)")
    print("=" * 60)
    
    # Define features and target
    X_reg = df.drop(columns=['fare'])
    y_reg = df['fare']
    
    # Split
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Identify numeric and categorical columns
    num_cols = ['pclass', 'age', 'sibsp', 'parch', 'survived']
    cat_cols = ['sex', 'embarked']
    
    # Preprocessor for regression
    reg_preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
        ]), cat_cols)
    ])
    
    reg_pipeline = Pipeline(steps=[
        ('preprocessor', reg_preprocessor),
        ('regressor', LinearRegression())
    ])
    
    reg_pipeline.fit(X_train_reg, y_train_reg)
    y_pred_reg = reg_pipeline.predict(X_test_reg)
    
    # Metrics
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    r2 = r2_score(y_test_reg, y_pred_reg)
    
    # Adjusted R2
    n = len(y_test_reg)

    # Get the actual number of features after preprocessing
    X_train_reg_transformed = reg_pipeline.named_steps['preprocessor'].transform(X_train_reg)
    p = X_train_reg_transformed.shape[1]

    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R-squared (R2): {r2:.4f}")
    print(f"Adjusted R-squared: {adj_r2:.4f}")
    
    # Residual Plot
    residuals = y_test_reg - y_pred_reg
    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred_reg, residuals, alpha=0.6, color='purple', edgecolors='k')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Fares')
    plt.ylabel('Residuals')
    plt.title('Regression Residuals Plot')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "09_residuals.png"), dpi=150)
    plt.close()
    print("Saved residual plot to charts/09_residuals.png")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'adj_r2': adj_r2
    }

def verify_saved_pipeline(best_pipeline):
    print("\n" + "=" * 60)
    print("PIPELINE SERIALIZATION & VERIFICATION")
    print("=" * 60)
    
    # Save complete pipeline (preprocessor + model estimator)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved complete pipeline to disk at '{MODEL_PATH}'")
    
    # Reload the pipeline
    loaded_pipeline = joblib.load(MODEL_PATH)
    print("Pipeline reloaded successfully.")
    
    # Create raw unprocessed mock data
    mock_data = pd.DataFrame({
        'pclass': [3, 1],
        'sex': ['male', 'female'],
        'age': [22.0, 38.0],
        'sibsp': [1, 0],
        'parch': [0, 0],
        'fare': [7.25, 71.28],
        'embarked': ['S', 'C']
    })
    
    # Predict on raw data
    preds = loaded_pipeline.predict(mock_data)
    probs = loaded_pipeline.predict_proba(mock_data)[:, 1]
    
    print("\nMock inputs:")
    print(mock_data)
    print(f"\nLoaded pipeline predictions: {preds}")
    print(f"Loaded pipeline probabilities: {probs}")

def main():
    # 1. Load data
    df = load_and_clean()
    
    # 2. Classification
    X_train, X_test, y_train, y_test, preprocessor, results = classification_pipeline(df)
    
    # 3. Class Imbalance handling
    imbalance_handling_comparison(X_train, X_test, y_train, y_test, preprocessor)
    
    # 4. Hyperparameter tuning
    best_pipeline = hyperparameter_tuning(X_train, y_train, preprocessor)
    
    # 5. Regression Side-task
    regression_side_task(df)
    
    # 6. Verify and save pipeline
    verify_saved_pipeline(best_pipeline)

if __name__ == "__main__":
    main()
