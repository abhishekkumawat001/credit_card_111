"""
Quick Start Example - Credit Card Fraud Detection
==================================================
This script demonstrates how to use the FraudDetectionSystem
for quick experimentation and custom workflows.
"""

from credit_card_fraud_detection import FraudDetectionSystem
import pandas as pd
import numpy as np

# =============================================================================
# EXAMPLE 1: Basic Usage - Run Complete Pipeline
# =============================================================================

def example_basic_usage():
    """Run the complete fraud detection pipeline."""
    print("="*80)
    print("EXAMPLE 1: Basic Usage - Complete Pipeline")
    print("="*80)
    
    # Initialize
    fds = FraudDetectionSystem('creditcard.csv')
    
    # Load data
    df = fds.load_data()
    
    # Run EDA
    fraud_indicators = fds.exploratory_data_analysis()
    
    # Preprocess
    X_train, X_test, y_train, y_test = fds.preprocess_data(remove_outliers=True)
    
    # Compare sampling strategies
    sampling_results = fds.compare_sampling_strategies()
    
    # Train models
    results = fds.train_models(use_smote=True)
    
    # Evaluate
    best_model = fds.evaluate_models(recall_threshold=0.85)
    
    # Generate report
    report = fds.generate_report(best_model)
    
    print("\n✓ Complete pipeline executed successfully!")
    return fds, best_model


# =============================================================================
# EXAMPLE 2: Custom Model Training
# =============================================================================

def example_custom_training():
    """Train specific models with custom parameters."""
    print("\n" + "="*80)
    print("EXAMPLE 2: Custom Model Training")
    print("="*80)
    
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, roc_auc_score
    from imblearn.over_sampling import SMOTE
    
    # Initialize and preprocess
    fds = FraudDetectionSystem('creditcard.csv')
    fds.load_data()
    X_train, X_test, y_train, y_test = fds.preprocess_data()
    
    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"\nAfter SMOTE: {len(X_train_resampled):,} samples")
    
    # Train custom Random Forest
    print("\nTraining Custom Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    rf_model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate
    y_pred = rf_model.predict(X_test)
    y_proba = rf_model.predict_proba(X_test)[:, 1]
    
    print("\nCustom Random Forest Results:")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return rf_model, feature_importance


# =============================================================================
# EXAMPLE 3: Threshold Optimization
# =============================================================================

def example_threshold_optimization():
    """Find optimal threshold for specific business requirements."""
    print("\n" + "="*80)
    print("EXAMPLE 3: Threshold Optimization")
    print("="*80)
    
    from sklearn.metrics import recall_score, precision_score, f1_score
    import matplotlib.pyplot as plt
    
    # Train a model
    fds = FraudDetectionSystem('creditcard.csv')
    fds.load_data()
    fds.preprocess_data()
    fds.train_models(use_smote=True)
    
    # Get best model predictions
    best_model_name = max(fds.results.items(), key=lambda x: x[1]['test_recall'])[0]
    y_proba = fds.results[best_model_name]['y_test_proba']
    
    print(f"\nOptimizing threshold for: {best_model_name}")
    
    # Business scenarios
    scenarios = {
        'High Recall (>95%)': {'min_recall': 0.95, 'metric': 'precision'},
        'Balanced (F1)': {'min_recall': 0.80, 'metric': 'f1'},
        'Low False Positives': {'min_recall': 0.85, 'metric': 'precision'}
    }
    
    print("\nBusiness Scenario Analysis:")
    print("-" * 80)
    
    for scenario_name, requirements in scenarios.items():
        min_recall = requirements['min_recall']
        
        # Find optimal threshold
        best_thresh = None
        best_metric = 0
        
        for thresh in np.linspace(0.1, 0.9, 100):
            y_pred = (y_proba >= thresh).astype(int)
            recall = recall_score(fds.y_test, y_pred)
            
            if recall >= min_recall:
                if requirements['metric'] == 'precision':
                    metric_val = precision_score(fds.y_test, y_pred, zero_division=0)
                else:
                    metric_val = f1_score(fds.y_test, y_pred)
                
                if metric_val > best_metric:
                    best_metric = metric_val
                    best_thresh = thresh
        
        if best_thresh:
            y_pred_opt = (y_proba >= best_thresh).astype(int)
            tp = ((fds.y_test == 1) & (y_pred_opt == 1)).sum()
            fp = ((fds.y_test == 0) & (y_pred_opt == 1)).sum()
            fn = ((fds.y_test == 1) & (y_pred_opt == 0)).sum()
            
            print(f"\n{scenario_name}:")
            print(f"  Optimal Threshold: {best_thresh:.3f}")
            print(f"  Recall: {recall_score(fds.y_test, y_pred_opt):.4f}")
            print(f"  Precision: {precision_score(fds.y_test, y_pred_opt):.4f}")
            print(f"  Frauds Caught: {tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}%)")
            print(f"  False Alarms: {fp:,}")
            print(f"  Review Workload: {(tp+fp)/len(fds.y_test)*100:.2f}%")


# =============================================================================
# EXAMPLE 4: Cross-Validation with Custom Metrics
# =============================================================================

def example_custom_cv():
    """Perform cross-validation with custom evaluation."""
    print("\n" + "="*80)
    print("EXAMPLE 4: Custom Cross-Validation")
    print("="*80)
    
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import make_scorer, recall_score
    from imblearn.over_sampling import SMOTE
    
    # Initialize
    fds = FraudDetectionSystem('creditcard.csv')
    fds.load_data()
    X_train, X_test, y_train, y_test = fds.preprocess_data()
    
    # Custom cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = LogisticRegression(max_iter=1000, random_state=42)
    
    print("\nRunning 5-Fold Cross-Validation with SMOTE...")
    
    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        # Split fold
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]
        
        # Apply SMOTE
        smote = SMOTE(random_state=42)
        X_fold_train_sm, y_fold_train_sm = smote.fit_resample(X_fold_train, y_fold_train)
        
        # Train and evaluate
        model.fit(X_fold_train_sm, y_fold_train_sm)
        y_pred = model.predict(X_fold_val)
        y_proba = model.predict_proba(X_fold_val)[:, 1]
        
        # Calculate custom metrics
        recall = recall_score(y_fold_val, y_pred)
        precision = precision_score(y_fold_val, y_pred)
        
        # Business metrics
        tp = ((y_fold_val == 1) & (y_pred == 1)).sum()
        fp = ((y_fold_val == 0) & (y_pred == 1)).sum()
        fn = ((y_fold_val == 1) & (y_pred == 0)).sum()
        
        cost_fp = 10  # Cost of investigating false positive
        cost_fn = 100  # Cost of missing fraud
        total_cost = (fp * cost_fp) + (fn * cost_fn)
        
        fold_results.append({
            'fold': fold,
            'recall': recall,
            'precision': precision,
            'total_cost': total_cost,
            'fp': fp,
            'fn': fn
        })
        
        print(f"\n  Fold {fold}:")
        print(f"    Recall: {recall:.4f}")
        print(f"    Precision: {precision:.4f}")
        print(f"    Estimated Cost: ${total_cost:,}")
    
    # Summary
    avg_recall = np.mean([r['recall'] for r in fold_results])
    avg_precision = np.mean([r['precision'] for r in fold_results])
    avg_cost = np.mean([r['total_cost'] for r in fold_results])
    
    print("\n" + "-"*80)
    print("Cross-Validation Summary:")
    print(f"  Average Recall: {avg_recall:.4f}")
    print(f"  Average Precision: {avg_precision:.4f}")
    print(f"  Average Cost per Validation Set: ${avg_cost:,.0f}")
    print("-"*80)


# =============================================================================
# EXAMPLE 5: Model Comparison on Test Set
# =============================================================================

def example_model_comparison():
    """Compare all models on the test set."""
    print("\n" + "="*80)
    print("EXAMPLE 5: Comprehensive Model Comparison")
    print("="*80)
    
    # Train all models
    fds = FraudDetectionSystem('creditcard.csv')
    fds.load_data()
    fds.preprocess_data()
    fds.train_models(use_smote=True)
    
    # Create comparison table
    comparison_data = []
    for name, result in fds.results.items():
        comparison_data.append({
            'Model': name,
            'Train_ROC_AUC': result['train_roc_auc'],
            'Test_ROC_AUC': result['test_roc_auc'],
            'Test_PR_AUC': result['test_pr_auc'],
            'Recall': result['test_recall'],
            'Precision': result['test_precision'],
            'F1': result['test_f1'],
            'Overfit': result['train_roc_auc'] - result['test_roc_auc']
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('Recall', ascending=False)
    
    print("\nModel Performance Comparison (Sorted by Recall):")
    print("="*120)
    print(comparison_df.to_string(index=False))
    print("="*120)
    
    # Identify best models
    best_recall = comparison_df.iloc[0]['Model']
    best_roc = comparison_df.loc[comparison_df['Test_ROC_AUC'].idxmax(), 'Model']
    best_f1 = comparison_df.loc[comparison_df['F1'].idxmax(), 'Model']
    
    print(f"\n✓ Best Recall: {best_recall}")
    print(f"✓ Best ROC-AUC: {best_roc}")
    print(f"✓ Best F1-Score: {best_f1}")
    
    return comparison_df


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("CREDIT CARD FRAUD DETECTION - QUICK START EXAMPLES")
    print("="*80)
    print("\nSelect an example to run:")
    print("1. Basic Usage - Complete Pipeline")
    print("2. Custom Model Training")
    print("3. Threshold Optimization")
    print("4. Custom Cross-Validation")
    print("5. Model Comparison")
    print("6. Run All Examples")
    
    choice = input("\nEnter choice (1-6): ").strip()
    
    try:
        if choice == '1':
            fds, best_model = example_basic_usage()
        elif choice == '2':
            rf_model, feature_importance = example_custom_training()
        elif choice == '3':
            example_threshold_optimization()
        elif choice == '4':
            example_custom_cv()
        elif choice == '5':
            comparison_df = example_model_comparison()
        elif choice == '6':
            print("\nRunning all examples...")
            example_basic_usage()
            example_custom_training()
            example_threshold_optimization()
            example_custom_cv()
            example_model_comparison()
        else:
            print("Invalid choice. Please run again with a valid option.")
    
    except FileNotFoundError:
        print("\n❌ Error: creditcard.csv not found!")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/mlg-ulb/creditcardfraud")
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
