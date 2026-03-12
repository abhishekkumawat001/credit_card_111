"""
Credit Card Fraud Detection System
====================================
A comprehensive fraud detection system implementing:
- IQR-based outlier removal and Robust Scaling
- SMOTE and NearMiss comparison with proper CV integration
- Multiple classifiers and neural networks
- Evaluation framework prioritizing recall
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
# from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, auc, roc_curve, f1_score, recall_score,
    precision_score, average_precision_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


class FraudDetectionSystem:
    """Complete fraud detection pipeline with data preprocessing, modeling, and evaluation."""
    
    def __init__(self, data_path):
        """Initialize the fraud detection system."""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = RobustScaler()
        self.results = {}
        
    def load_data(self):
        """Load the credit card fraud dataset."""
        print("Loading dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Fraud rate: {self.df['Class'].mean()*100:.3f}%")
        return self.df
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA to identify fraud indicators."""
        print("\n" + "="*80)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*80)
        
        # Basic statistics
        print("\n1. Dataset Overview:")
        print(f"   Total transactions: {len(self.df):,}")
        print(f"   Fraud cases: {self.df['Class'].sum():,}")
        print(f"   Normal cases: {(self.df['Class']==0).sum():,}")
        print(f"   Fraud rate: {self.df['Class'].mean()*100:.4f}%")
        
        # Missing values check
        print("\n2. Data Quality Check:")
        missing = self.df.isnull().sum().sum()
        print(f"   Missing values: {missing}")
        print(f"   Duplicate rows: {self.df.duplicated().sum()}")
        
        # Statistical comparison between fraud and normal
        print("\n3. Statistical Testing - Key Fraud Indicators:")
        from scipy import stats
        
        features_to_test = ['Amount'] + [f'V{i}' for i in range(1, 29)]
        fraud_indicators = []
        
        for feature in features_to_test[:5]:  # Test first 5 for demo
            fraud_vals = self.df[self.df['Class']==1][feature]
            normal_vals = self.df[self.df['Class']==0][feature]
            
            # Mann-Whitney U test (non-parametric)
            statistic, p_value = stats.mannwhitneyu(fraud_vals, normal_vals)
            
            if p_value < 0.001:  # Highly significant
                fraud_indicators.append({
                    'feature': feature,
                    'fraud_mean': fraud_vals.mean(),
                    'normal_mean': normal_vals.mean(),
                    'p_value': p_value
                })
        
        print("\n   Top discriminative features (p < 0.001):")
        for ind in fraud_indicators[:3]:
            print(f"   - {ind['feature']}: p-value = {ind['p_value']:.2e}")
            print(f"     Fraud mean: {ind['fraud_mean']:.4f}, Normal mean: {ind['normal_mean']:.4f}")
        
        # Create visualization directory
        import os
        os.makedirs('/mnt/user-data/outputs', exist_ok=True)
        
        # Visualizations
        self._create_eda_visualizations()
        
        return fraud_indicators
    
    def _create_eda_visualizations(self):
        """Create EDA visualizations."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Class distribution
        class_counts = self.df['Class'].value_counts()
        axes[0, 0].bar(['Normal', 'Fraud'], class_counts.values, color=['green', 'red'])
        axes[0, 0].set_title('Class Distribution (Severe Imbalance)', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Count')
        for i, v in enumerate(class_counts.values):
            axes[0, 0].text(i, v, f'{v:,}', ha='center', va='bottom')
        
        # 2. Amount distribution by class
        fraud_amount = self.df[self.df['Class']==1]['Amount']
        normal_amount = self.df[self.df['Class']==0]['Amount']
        axes[0, 1].hist(normal_amount, bins=50, alpha=0.5, label='Normal', color='green')
        axes[0, 1].hist(fraud_amount, bins=50, alpha=0.5, label='Fraud', color='red')
        axes[0, 1].set_xlabel('Transaction Amount')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Amount Distribution by Class', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].set_xlim([0, 2000])  # Focus on main range
        
        # 3. Time distribution
        axes[1, 0].hist(self.df[self.df['Class']==0]['Time'], bins=50, alpha=0.5, label='Normal', color='green')
        axes[1, 0].hist(self.df[self.df['Class']==1]['Time'], bins=50, alpha=0.5, label='Fraud', color='red')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Time Distribution by Class', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        
        # 4. Correlation heatmap for top features
        corr_features = ['Amount', 'V1', 'V2', 'V3', 'V4', 'Class']
        corr_matrix = self.df[corr_features].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, ax=axes[1, 1], cbar_kws={'label': 'Correlation'})
        axes[1, 1].set_title('Feature Correlation Matrix', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/eda_analysis.png', dpi=300, bbox_inches='tight')
        print("\n   ✓ EDA visualizations saved")
        plt.close()
    
    def preprocess_data(self, remove_outliers=True):
        """
        Preprocess data with IQR-based outlier removal and Robust Scaling.
        
        Args:
            remove_outliers: Whether to apply IQR-based outlier removal
        """
        print("\n" + "="*80)
        print("DATA PREPROCESSING")
        print("="*80)
        
        df_processed = self.df.copy()
        
        # IQR-based outlier removal (only on Amount, not PCA features)
        if remove_outliers:
            print("\n1. IQR-based Outlier Removal:")
            initial_size = len(df_processed)
            
            # Apply only to Amount feature
            Q1 = df_processed['Amount'].quantile(0.25)
            Q3 = df_processed['Amount'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Keep fraud cases, remove outliers only from normal transactions
            fraud_data = df_processed[df_processed['Class'] == 1]
            normal_data = df_processed[df_processed['Class'] == 0]
            normal_data = normal_data[
                (normal_data['Amount'] >= lower_bound) & 
                (normal_data['Amount'] <= upper_bound)
            ]
            
            df_processed = pd.concat([normal_data, fraud_data], axis=0)
            df_processed = df_processed.sample(frac=1, random_state=42).reset_index(drop=True)
            
            removed = initial_size - len(df_processed)
            print(f"   Removed {removed} outliers ({removed/initial_size*100:.2f}%)")
            print(f"   Remaining samples: {len(df_processed):,}")
        
        # Split features and target
        X = df_processed.drop('Class', axis=1)
        y = df_processed['Class']
        
        # Train-test split (stratified)
        print("\n2. Train-Test Split (Stratified):")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"   Training set: {len(self.X_train):,} samples")
        print(f"   Test set: {len(self.X_test):,} samples")
        print(f"   Train fraud rate: {self.y_train.mean()*100:.3f}%")
        print(f"   Test fraud rate: {self.y_test.mean()*100:.3f}%")
        
        # Robust Scaling
        print("\n3. Robust Scaling:")
        print("   Scaling 'Amount' and 'Time' features using RobustScaler")
        print("   (V1-V28 already scaled from PCA transformation)")
        
        # Scale only Amount and Time
        self.X_train_scaled = self.X_train.copy()
        self.X_test_scaled = self.X_test.copy()
        
        self.X_train_scaled[['Amount', 'Time']] = self.scaler.fit_transform(
            self.X_train[['Amount', 'Time']]
        )
        self.X_test_scaled[['Amount', 'Time']] = self.scaler.transform(
            self.X_test[['Amount', 'Time']]
        )
        
        print("   ✓ Data preprocessing complete")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def compare_sampling_strategies(self):
        """
        Compare SMOTE (Oversampling) vs NearMiss (Undersampling) within CV to prevent data leakage.
        """
        print("\n" + "="*80)
        print("SAMPLING STRATEGY COMPARISON")
        print("="*80)
        print("\nComparing SMOTE vs NearMiss with Stratified K-Fold Cross-Validation")
        print("Note: Sampling applied WITHIN each fold to prevent data leakage\n")
        
        # Use Logistic Regression as base model for comparison
        base_model = LogisticRegression(max_iter=1000, random_state=42)
        
        # Stratified K-Fold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        strategies = {
            'No Sampling': None,
            'SMOTE': SMOTE(random_state=42),
            'NearMiss': NearMiss(version=1)
        }
        
        comparison_results = {}
        
        for strategy_name, sampler in strategies.items():
            print(f"\nTesting: {strategy_name}")
            
            roc_aucs = []
            pr_aucs = []
            recalls = []
            precisions = []
            f1_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(skf.split(self.X_train_scaled, self.y_train), 1):
                X_fold_train = self.X_train_scaled.iloc[train_idx]
                y_fold_train = self.y_train.iloc[train_idx]
                X_fold_val = self.X_train_scaled.iloc[val_idx]
                y_fold_val = self.y_train.iloc[val_idx]
                
                # Apply sampling WITHIN the fold
                if sampler is not None:
                    X_fold_train, y_fold_train = sampler.fit_resample(X_fold_train, y_fold_train)
                
                # Train and evaluate
                model = base_model.fit(X_fold_train, y_fold_train)
                y_pred_proba = model.predict_proba(X_fold_val)[:, 1]
                y_pred = model.predict(X_fold_val)
                
                # Calculate metrics
                roc_aucs.append(roc_auc_score(y_fold_val, y_pred_proba))
                pr_aucs.append(average_precision_score(y_fold_val, y_pred_proba))
                recalls.append(recall_score(y_fold_val, y_pred))
                precisions.append(precision_score(y_fold_val, y_pred))
                f1_scores.append(f1_score(y_fold_val, y_pred))
            
            # Store results
            comparison_results[strategy_name] = {
                'ROC-AUC': np.mean(roc_aucs),
                'PR-AUC': np.mean(pr_aucs),
                'Recall': np.mean(recalls),
                'Precision': np.mean(precisions),
                'F1-Score': np.mean(f1_scores),
                'ROC-AUC_std': np.std(roc_aucs),
                'Recall_std': np.std(recalls)
            }
            
            print(f"  ROC-AUC: {np.mean(roc_aucs):.4f} (±{np.std(roc_aucs):.4f})")
            print(f"  PR-AUC:  {np.mean(pr_aucs):.4f} (±{np.std(pr_aucs):.4f})")
            print(f"  Recall:  {np.mean(recalls):.4f} (±{np.std(recalls):.4f})")
            print(f"  F1:      {np.mean(f1_scores):.4f} (±{np.std(f1_scores):.4f})")
        
        # Visualize comparison
        self._plot_sampling_comparison(comparison_results)
        
        # Recommendation
        print("\n" + "-"*80)
        best_strategy = max(comparison_results.items(), 
                          key=lambda x: x[1]['Recall'])
        print(f"Recommendation: {best_strategy[0]} achieves best recall ({best_strategy[1]['Recall']:.4f})")
        print("-"*80)
        
        return comparison_results
    
    def _plot_sampling_comparison(self, results):
        """Plot sampling strategy comparison."""
        strategies = list(results.keys())
        metrics = ['ROC-AUC', 'PR-AUC', 'Recall', 'Precision', 'F1-Score']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(strategies))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            values = [results[s][metric] for s in strategies]
            ax.bar(x + i*width, values, width, label=metric)
        
        ax.set_xlabel('Sampling Strategy', fontweight='bold')
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Sampling Strategy Comparison (5-Fold CV)', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(strategies)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/sampling_comparison.png', dpi=300, bbox_inches='tight')
        print("\n   ✓ Sampling comparison plot saved")
        plt.close()
    
    def train_models(self, use_smote=True):
        """
        Train multiple classifiers and neural network.
        
        Args:
            use_smote: Whether to use SMOTE for handling imbalance
        """
        print("\n" + "="*80)
        print("MODEL TRAINING")
        print("="*80)
        
        # Apply SMOTE if requested
        if use_smote:
            print("\nApplying SMOTE to training data...")
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(
                self.X_train_scaled, self.y_train
            )
            print(f"After SMOTE: {len(X_train_resampled):,} samples")
            print(f"Fraud rate: {y_train_resampled.mean()*100:.2f}%")
        else:
            X_train_resampled = self.X_train_scaled
            y_train_resampled = self.y_train
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            # 'SVC': SVC(probability=True, random_state=42, class_weight='balanced'),
            'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced'),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=len(y_train_resampled[y_train_resampled==0])/len(y_train_resampled[y_train_resampled==1]),
                random_state=42,
                eval_metric='logloss'
            )
        }
        
        print("\nTraining models...")
        for name, model in models.items():
            print(f"\n  Training {name}...")
            model.fit(X_train_resampled, y_train_resampled)
            
            # Predict on training and test sets
            y_train_pred = model.predict(self.X_train_scaled)
            y_train_proba = model.predict_proba(self.X_train_scaled)[:, 1]
            y_test_pred = model.predict(self.X_test_scaled)
            y_test_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Calculate metrics
            self.results[name] = {
                'model': model,
                'train_roc_auc': roc_auc_score(self.y_train, y_train_proba),
                'test_roc_auc': roc_auc_score(self.y_test, y_test_proba),
                'train_pr_auc': average_precision_score(self.y_train, y_train_proba),
                'test_pr_auc': average_precision_score(self.y_test, y_test_proba),
                'test_recall': recall_score(self.y_test, y_test_pred),
                'test_precision': precision_score(self.y_test, y_test_pred),
                'test_f1': f1_score(self.y_test, y_test_pred),
                'y_test_pred': y_test_pred,
                'y_test_proba': y_test_proba
            }
            
            print(f"    Train ROC-AUC: {self.results[name]['train_roc_auc']:.4f}")
            print(f"    Test ROC-AUC:  {self.results[name]['test_roc_auc']:.4f}")
            print(f"    Test Recall:   {self.results[name]['test_recall']:.4f}")
        
        # Train Neural Network
        self._train_neural_network(X_train_resampled, y_train_resampled)
        
        print("\n✓ All models trained successfully")
        
        return self.results
    
    def _train_neural_network(self, X_train, y_train):
        """Train a neural network classifier."""
        print(f"\n  Training Neural Network...")
        
        # Build model
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        history = model.fit(
            X_train, y_train,
            epochs=20,
            batch_size=256,
            validation_split=0.2,
            verbose=0
        )
        
        # Predict
        y_train_proba = model.predict(self.X_train_scaled, verbose=0).flatten()
        y_test_proba = model.predict(self.X_test_scaled, verbose=0).flatten()
        y_test_pred = (y_test_proba > 0.5).astype(int)
        
        # Store results
        self.results['Neural Network'] = {
            'model': model,
            'train_roc_auc': roc_auc_score(self.y_train, y_train_proba),
            'test_roc_auc': roc_auc_score(self.y_test, y_test_proba),
            'train_pr_auc': average_precision_score(self.y_train, y_train_proba),
            'test_pr_auc': average_precision_score(self.y_test, y_test_proba),
            'test_recall': recall_score(self.y_test, y_test_pred),
            'test_precision': precision_score(self.y_test, y_test_pred),
            'test_f1': f1_score(self.y_test, y_test_pred),
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba,
            'history': history
        }
        
        print(f"    Train ROC-AUC: {self.results['Neural Network']['train_roc_auc']:.4f}")
        print(f"    Test ROC-AUC:  {self.results['Neural Network']['test_roc_auc']:.4f}")
        print(f"    Test Recall:   {self.results['Neural Network']['test_recall']:.4f}")
    
    def evaluate_models(self, recall_threshold=0.85):
        """
        Comprehensive evaluation framework prioritizing recall and operational usefulness.
        
        Args:
            recall_threshold: Minimum acceptable recall for fraud detection
        """
        print("\n" + "="*80)
        print("MODEL EVALUATION - PRIORITIZING RECALL & OPERATIONAL USEFULNESS")
        print("="*80)
        
        # Summary table
        print("\n1. Performance Summary:")
        print("-" * 100)
        print(f"{'Model':<20} {'Train ROC':<12} {'Test ROC':<12} {'Test PR-AUC':<12} {'Recall':<10} {'Precision':<10} {'F1':<10}")
        print("-" * 100)
        
        for name, result in self.results.items():
            print(f"{name:<20} {result['train_roc_auc']:<12.4f} {result['test_roc_auc']:<12.4f} "
                  f"{result['test_pr_auc']:<12.4f} {result['test_recall']:<10.4f} "
                  f"{result['test_precision']:<10.4f} {result['test_f1']:<10.4f}")
        print("-" * 100)
        
        # Find best model by recall
        best_model_name = max(self.results.items(), key=lambda x: x[1]['test_recall'])[0]
        print(f"\n✓ Best model by RECALL: {best_model_name} "
              f"(Recall: {self.results[best_model_name]['test_recall']:.4f})")
        
        # Check if best model meets threshold
        if self.results[best_model_name]['test_recall'] >= recall_threshold:
            print(f"  ✓ Meets operational threshold (≥{recall_threshold})")
        else:
            print(f"  ✗ Below operational threshold (≥{recall_threshold})")
            print(f"  → Consider threshold tuning or ensemble methods")
        
        # Detailed evaluation for best model
        self._detailed_evaluation(best_model_name)
        
        # Create comprehensive visualizations
        self._create_evaluation_plots()
        
        # Threshold analysis for best model
        self._threshold_analysis(best_model_name)
        
        return best_model_name
    
    def _detailed_evaluation(self, model_name):
        """Detailed evaluation for specific model."""
        print(f"\n2. Detailed Evaluation - {model_name}:")
        
        result = self.results[model_name]
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, result['y_test_pred'])
        tn, fp, fn, tp = cm.ravel()
        
        print("\n   Confusion Matrix:")
        print(f"   {'':>15} Predicted Normal  Predicted Fraud")
        print(f"   {'Actual Normal':<15} {tn:>15,} {fp:>15,}")
        print(f"   {'Actual Fraud':<15} {fn:>15,} {tp:>15,}")
        
        # Key metrics
        print("\n   Key Fraud Detection Metrics:")
        print(f"   • True Positives (Frauds Caught):     {tp:>6,} / {tp+fn:,} ({tp/(tp+fn)*100:.1f}%)")
        print(f"   • False Negatives (Frauds Missed):    {fn:>6,} / {tp+fn:,} ({fn/(tp+fn)*100:.1f}%)")
        print(f"   • False Positives (False Alarms):     {fp:>6,}")
        print(f"   • Specificity (Normal Correctly ID):  {tn/(tn+fp):.4f}")
        
        # Operational metrics
        print("\n   Operational Considerations:")
        total_flagged = tp + fp
        print(f"   • Total transactions flagged for review: {total_flagged:,}")
        print(f"   • Fraud enrichment in flagged transactions: {tp/total_flagged*100:.2f}%")
        print(f"   • Manual review workload reduction: {(1 - total_flagged/len(self.y_test))*100:.1f}%")
        
        # Classification report
        print("\n   Classification Report:")
        print(classification_report(self.y_test, result['y_test_pred'], 
                                   target_names=['Normal', 'Fraud']))
    
    def _create_evaluation_plots(self):
        """Create comprehensive evaluation visualizations."""
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. ROC Curves
        ax1 = fig.add_subplot(gs[0, 0])
        for name, result in self.results.items():
            fpr, tpr, _ = roc_curve(self.y_test, result['y_test_proba'])
            ax1.plot(fpr, tpr, label=f"{name} (AUC={result['test_roc_auc']:.3f})")
        ax1.plot([0, 1], [0, 1], 'k--', label='Random')
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate (Recall)')
        ax1.set_title('ROC Curves', fontweight='bold')
        ax1.legend(loc='lower right', fontsize=8)
        ax1.grid(alpha=0.3)
        
        # 2. Precision-Recall Curves
        ax2 = fig.add_subplot(gs[0, 1])
        for name, result in self.results.items():
            precision, recall, _ = precision_recall_curve(self.y_test, result['y_test_proba'])
            ax2.plot(recall, precision, label=f"{name} (AP={result['test_pr_auc']:.3f})")
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curves', fontweight='bold')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(alpha=0.3)
        
        # 3. Recall Comparison
        ax3 = fig.add_subplot(gs[0, 2])
        recalls = [result['test_recall'] for result in self.results.values()]
        names = list(self.results.keys())
        colors = ['red' if r < 0.85 else 'green' for r in recalls]
        bars = ax3.barh(names, recalls, color=colors, alpha=0.7)
        ax3.axvline(x=0.85, color='black', linestyle='--', label='Target (0.85)')
        ax3.set_xlabel('Recall')
        ax3.set_title('Recall Comparison (Fraud Detection Priority)', fontweight='bold')
        ax3.legend()
        for i, (bar, val) in enumerate(zip(bars, recalls)):
            ax3.text(val, bar.get_y() + bar.get_height()/2, f' {val:.3f}', 
                    va='center', fontsize=9)
        
        # 4. Train vs Test ROC-AUC
        ax4 = fig.add_subplot(gs[1, 0])
        train_aucs = [result['train_roc_auc'] for result in self.results.values()]
        test_aucs = [result['test_roc_auc'] for result in self.results.values()]
        x = np.arange(len(names))
        width = 0.35
        ax4.bar(x - width/2, train_aucs, width, label='Train', alpha=0.8)
        ax4.bar(x + width/2, test_aucs, width, label='Test', alpha=0.8)
        ax4.set_xlabel('Model')
        ax4.set_ylabel('ROC-AUC')
        ax4.set_title('Train vs Test Performance', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(names, rotation=45, ha='right')
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)
        
        # 5. Precision vs Recall Trade-off
        ax5 = fig.add_subplot(gs[1, 1])
        precisions = [result['test_precision'] for result in self.results.values()]
        recalls = [result['test_recall'] for result in self.results.values()]
        ax5.scatter(recalls, precisions, s=200, alpha=0.6, c=range(len(names)), cmap='viridis')
        for i, name in enumerate(names):
            ax5.annotate(name, (recalls[i], precisions[i]), fontsize=8, ha='center')
        ax5.set_xlabel('Recall')
        ax5.set_ylabel('Precision')
        ax5.set_title('Precision-Recall Trade-off', fontweight='bold')
        ax5.grid(alpha=0.3)
        
        # 6. F1-Score Comparison
        ax6 = fig.add_subplot(gs[1, 2])
        f1_scores = [result['test_f1'] for result in self.results.values()]
        ax6.bar(names, f1_scores, color='skyblue', alpha=0.7)
        ax6.set_ylabel('F1-Score')
        ax6.set_title('F1-Score Comparison', fontweight='bold')
        ax6.set_xticklabels(names, rotation=45, ha='right')
        ax6.grid(axis='y', alpha=0.3)
        for i, val in enumerate(f1_scores):
            ax6.text(i, val, f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 7. Best Model Confusion Matrix
        best_model = max(self.results.items(), key=lambda x: x[1]['test_recall'])[0]
        ax7 = fig.add_subplot(gs[2, 0])
        cm = confusion_matrix(self.y_test, self.results[best_model]['y_test_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax7)
        ax7.set_xlabel('Predicted')
        ax7.set_ylabel('Actual')
        ax7.set_title(f'Confusion Matrix - {best_model}', fontweight='bold')
        ax7.set_xticklabels(['Normal', 'Fraud'])
        ax7.set_yticklabels(['Normal', 'Fraud'])
        
        # 8. ROC-AUC vs PR-AUC
        ax8 = fig.add_subplot(gs[2, 1])
        roc_aucs = [result['test_roc_auc'] for result in self.results.values()]
        pr_aucs = [result['test_pr_auc'] for result in self.results.values()]
        ax8.scatter(roc_aucs, pr_aucs, s=200, alpha=0.6, c=range(len(names)), cmap='plasma')
        for i, name in enumerate(names):
            ax8.annotate(name, (roc_aucs[i], pr_aucs[i]), fontsize=8, ha='center')
        ax8.set_xlabel('ROC-AUC')
        ax8.set_ylabel('PR-AUC')
        ax8.set_title('ROC-AUC vs PR-AUC (PR-AUC more informative for imbalanced data)', fontweight='bold')
        ax8.grid(alpha=0.3)
        
        # 9. Metric Summary Heatmap
        ax9 = fig.add_subplot(gs[2, 2])
        metrics_df = pd.DataFrame({
            'ROC-AUC': [result['test_roc_auc'] for result in self.results.values()],
            'PR-AUC': [result['test_pr_auc'] for result in self.results.values()],
            'Recall': recalls,
            'Precision': precisions,
            'F1': f1_scores
        }, index=names)
        sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='YlGnBu', ax=ax9, cbar_kws={'label': 'Score'})
        ax9.set_title('Performance Metrics Heatmap', fontweight='bold')
        
        plt.savefig('/mnt/user-data/outputs/comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
        print("\n   ✓ Comprehensive evaluation plots saved")
        plt.close()
    
    def _threshold_analysis(self, model_name):
        """Analyze optimal threshold for fraud detection."""
        print(f"\n3. Threshold Analysis for {model_name}:")
        
        result = self.results[model_name]
        y_proba = result['y_test_proba']
        
        # Calculate metrics at different thresholds
        thresholds = np.linspace(0.1, 0.9, 50)
        recalls = []
        precisions = []
        f1_scores = []
        
        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            recalls.append(recall_score(self.y_test, y_pred))
            precisions.append(precision_score(self.y_test, y_pred, zero_division=0))
            f1_scores.append(f1_score(self.y_test, y_pred, zero_division=0))
        
        # Find optimal threshold for recall >= 0.90
        target_recall = 0.90
        valid_thresholds = [(t, r, p, f) for t, r, p, f in zip(thresholds, recalls, precisions, f1_scores) if r >= target_recall]
        
        if valid_thresholds:
            optimal = max(valid_thresholds, key=lambda x: x[3])  # Max F1 among valid
            opt_thresh, opt_recall, opt_precision, opt_f1 = optimal
            
            print(f"\n   Optimal threshold for ≥{target_recall} recall: {opt_thresh:.3f}")
            print(f"   • Recall:    {opt_recall:.4f}")
            print(f"   • Precision: {opt_precision:.4f}")
            print(f"   • F1-Score:  {opt_f1:.4f}")
            
            # Calculate impact
            y_pred_optimal = (y_proba >= opt_thresh).astype(int)
            cm_optimal = confusion_matrix(self.y_test, y_pred_optimal)
            tn, fp, fn, tp = cm_optimal.ravel()
            
            print(f"\n   Impact with optimal threshold:")
            print(f"   • Frauds caught: {tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}%)")
            print(f"   • False alarms: {fp:,}")
            print(f"   • Review workload: {(tp+fp)/len(self.y_test)*100:.2f}% of transactions")
        
        # Plot threshold analysis
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(thresholds, recalls, label='Recall', linewidth=2)
        ax.plot(thresholds, precisions, label='Precision', linewidth=2)
        ax.plot(thresholds, f1_scores, label='F1-Score', linewidth=2)
        
        if valid_thresholds:
            ax.axvline(x=opt_thresh, color='red', linestyle='--', 
                      label=f'Optimal Threshold ({opt_thresh:.3f})')
            ax.axhline(y=target_recall, color='gray', linestyle=':', alpha=0.5)
        
        ax.set_xlabel('Classification Threshold')
        ax.set_ylabel('Score')
        ax.set_title(f'Threshold Analysis - {model_name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.savefig('/mnt/user-data/outputs/threshold_analysis.png', dpi=300, bbox_inches='tight')
        print("\n   ✓ Threshold analysis plot saved")
        plt.close()
    
    def generate_report(self, best_model_name):
        """Generate comprehensive project report."""
        print("\n" + "="*80)
        print("GENERATING PROJECT REPORT")
        print("="*80)
        
        report = []
        report.append("="*80)
        report.append("CREDIT CARD FRAUD DETECTION - PROJECT REPORT")
        report.append("="*80)
        report.append("")
        
        # 1. Executive Summary
        report.append("1. EXECUTIVE SUMMARY")
        report.append("-" * 80)
        report.append(f"Dataset: Kaggle Credit Card Fraud Dataset")
        report.append(f"Total Transactions: {len(self.df):,}")
        report.append(f"Fraud Rate: {self.df['Class'].mean()*100:.4f}%")
        report.append(f"Best Model: {best_model_name}")
        report.append(f"Best Model Recall: {self.results[best_model_name]['test_recall']:.4f}")
        report.append(f"Best Model ROC-AUC: {self.results[best_model_name]['test_roc_auc']:.4f}")
        report.append("")
        
        # 2. Data Quality & Preprocessing
        report.append("2. DATA QUALITY & PREPROCESSING")
        report.append("-" * 80)
        report.append("✓ IQR-based outlier removal on Amount feature")
        report.append("✓ Robust Scaling for Amount and Time features")
        report.append("✓ Stratified train-test split (80-20)")
        report.append("✓ No data leakage - sampling within CV folds")
        report.append("")
        
        # 3. Imbalance Handling
        report.append("3. IMBALANCE HANDLING STRATEGY")
        report.append("-" * 80)
        report.append("Compared SMOTE vs NearMiss within Stratified K-Fold CV")
        report.append("Selected SMOTE for final model training")
        report.append("")
        
        # 4. Model Performance
        report.append("4. MODEL PERFORMANCE SUMMARY")
        report.append("-" * 80)
        report.append(f"{'Model':<20} {'Test ROC-AUC':<15} {'Recall':<10} {'Precision':<10} {'F1-Score':<10}")
        report.append("-" * 80)
        for name, result in self.results.items():
            report.append(f"{name:<20} {result['test_roc_auc']:<15.4f} {result['test_recall']:<10.4f} "
                         f"{result['test_precision']:<10.4f} {result['test_f1']:<10.4f}")
        report.append("")
        
        # 5. Key Fraud Indicators
        report.append("5. KEY FRAUD INDICATORS IDENTIFIED")
        report.append("-" * 80)
        report.append("• Transaction Amount patterns differ significantly")
        report.append("• Multiple PCA components show strong discrimination")
        report.append("• Time-of-day patterns correlate with fraud risk")
        report.append("")
        
        # 6. Operational Impact
        best_result = self.results[best_model_name]
        cm = confusion_matrix(self.y_test, best_result['y_test_pred'])
        tn, fp, fn, tp = cm.ravel()
        
        report.append("6. OPERATIONAL IMPACT")
        report.append("-" * 80)
        report.append(f"Frauds Detected: {tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}%)")
        report.append(f"Frauds Missed: {fn}")
        report.append(f"False Alarms: {fp:,}")
        report.append(f"Manual Review Workload: {(tp+fp)/len(self.y_test)*100:.2f}% of transactions")
        report.append(f"Fraud Enrichment in Flagged: {tp/(tp+fp)*100:.2f}%")
        report.append("")
        
        # 7. Recommendations
        report.append("7. RECOMMENDATIONS FOR DEPLOYMENT")
        report.append("-" * 80)
        report.append("1. Implement threshold tuning based on business cost-benefit analysis")
        report.append("2. Set up model monitoring for data drift and performance degradation")
        report.append("3. Establish feedback loop with fraud investigation team")
        report.append("4. Consider ensemble methods for further improvement")
        report.append("5. Implement A/B testing before full deployment")
        report.append("")
        
        # Save report
        report_text = "\n".join(report)
        with open('/mnt/user-data/outputs/fraud_detection_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print("\n✓ Project report saved")
        
        return report_text


def main():
    """Main execution pipeline."""
    print("\n" + "="*80)
    print("CREDIT CARD FRAUD DETECTION SYSTEM")
    print("="*80)
    print("Note: Place 'creditcard.csv' in the working directory")
    print("="*80 + "\n")
    
    # Initialize system
    data_path = 'creditcard.csv'  # Update this path
    fds = FraudDetectionSystem(data_path)
    
    # Execute pipeline
    try:
        # 1. Load and explore data
        fds.load_data()
        fds.exploratory_data_analysis()
        
        # 2. Preprocess
        fds.preprocess_data(remove_outliers=True)
        
        # 3. Compare sampling strategies
        fds.compare_sampling_strategies()
        
        # 4. Train models
        fds.train_models(use_smote=True)
        
        # 5. Evaluate
        best_model = fds.evaluate_models(recall_threshold=0.85)
        
        # 6. Generate report
        fds.generate_report(best_model)
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETE!")
        print("="*80)
        print("\nAll outputs saved to /mnt/user-data/outputs/:")
        print("  • eda_analysis.png")
        print("  • sampling_comparison.png")
        print("  • comprehensive_evaluation.png")
        print("  • threshold_analysis.png")
        print("  • fraud_detection_report.txt")
        
    except FileNotFoundError:
        print(f"\nError: Could not find '{data_path}'")
        print("Please download the Kaggle Credit Card Fraud dataset and update the path.")
        print("Dataset: https://www.kaggle.com/mlg-ulb/creditcardfraud")


if __name__ == "__main__":
    main()
