import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc, 
                            precision_recall_curve, classification_report)
from sklearn.calibration import calibration_curve

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

def visualize_model_performance(model, X_test, y_test, y_prob, feature_names):
    """
    Creates comprehensive visualizations for the NFL prediction model
    
    Parameters:
    - model: trained model
    - X_test: test features
    - y_test: true labels
    - y_prob: predicted probabilities
    - feature_names: list of feature names
    """
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Confusion Matrix
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label')
    axes[0, 0].set_xlabel('Predicted Label')
    axes[0, 0].set_xticklabels(['Away Win', 'Home Win'])
    axes[0, 0].set_yticklabels(['Away Win', 'Home Win'])
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    axes[0, 2].plot(recall, precision, color='blue', lw=2)
    axes[0, 2].set_xlabel('Recall')
    axes[0, 2].set_ylabel('Precision')
    axes[0, 2].set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Feature Importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]  # Top 10
        
        axes[1, 0].barh(range(len(indices)), importances[indices], color='steelblue')
        axes[1, 0].set_yticks(range(len(indices)))
        axes[1, 0].set_yticklabels([feature_names[i] for i in indices])
        axes[1, 0].set_xlabel('Importance')
        axes[1, 0].set_title('Top 10 Feature Importances', fontsize=14, fontweight='bold')
        axes[1, 0].invert_yaxis()
    
    # 5. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    axes[1, 1].plot(prob_pred, prob_true, marker='o', linewidth=2, label='Model')
    axes[1, 1].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('True Probability')
    axes[1, 1].set_title('Calibration Curve', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Prediction Distribution
    axes[1, 2].hist(y_prob[y_test == 0], bins=30, alpha=0.5, label='Away Wins', color='red')
    axes[1, 2].hist(y_prob[y_test == 1], bins=30, alpha=0.5, label='Home Wins', color='green')
    axes[1, 2].set_xlabel('Predicted Probability of Home Win')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title('Distribution of Predicted Probabilities', fontsize=14, fontweight='bold')
    axes[1, 2].legend()
    axes[1, 2].axvline(x=0.5, color='black', linestyle='--', linewidth=1)
    
    plt.tight_layout()
    plt.savefig('nfl_model_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def visualize_spread_analysis(df, y_prob, spread_col='spread_favorite'):
    """
    Analyzes how spread_favorite relates to predictions
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Create a temporary dataframe
    analysis_df = pd.DataFrame({
        'spread': df[spread_col],
        'actual_home_win': df['home_win'],
        'predicted_prob': y_prob
    })
    
    # 1. Spread vs Actual Home Win Rate
    spread_bins = pd.cut(analysis_df['spread'], bins=15)
    win_rate_by_spread = analysis_df.groupby(spread_bins)['actual_home_win'].mean()
    
    bin_centers = [interval.mid for interval in win_rate_by_spread.index]
    axes[0].scatter(bin_centers, win_rate_by_spread.values, s=100, alpha=0.6)
    axes[0].set_xlabel('Point Spread (Negative = Home Favored)')
    axes[0].set_ylabel('Actual Home Win Rate')
    axes[0].set_title('Home Win Rate vs Point Spread', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0.5, color='red', linestyle='--', label='50%')
    axes[0].legend()
    
    # 2. Spread vs Predicted Probability
    pred_by_spread = analysis_df.groupby(spread_bins)['predicted_prob'].mean()
    
    axes[1].scatter(bin_centers, pred_by_spread.values, s=100, alpha=0.6, color='orange')
    axes[1].set_xlabel('Point Spread (Negative = Home Favored)')
    axes[1].set_ylabel('Model Predicted Probability')
    axes[1].set_title('Model Predictions vs Point Spread', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0.5, color='red', linestyle='--', label='50%')
    axes[1].legend()
    
    # 3. Model Accuracy by Spread Range
    analysis_df['correct'] = (
        ((analysis_df['predicted_prob'] >= 0.5) & (analysis_df['actual_home_win'] == 1)) |
        ((analysis_df['predicted_prob'] < 0.5) & (analysis_df['actual_home_win'] == 0))
    )
    
    accuracy_by_spread = analysis_df.groupby(spread_bins)['correct'].mean()
    
    axes[2].bar(range(len(accuracy_by_spread)), accuracy_by_spread.values, 
                color='steelblue', alpha=0.7)
    axes[2].set_xlabel('Point Spread Range')
    axes[2].set_ylabel('Model Accuracy')
    axes[2].set_title('Model Accuracy by Spread Range', fontsize=14, fontweight='bold')
    axes[2].axhline(y=0.5, color='red', linestyle='--', label='Baseline')
    axes[2].set_xticklabels([f'{interval.left:.1f}' for interval in accuracy_by_spread.index], 
                            rotation=45)
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('spread_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def plot_betting_line_comparison(df):
    """
    Compare over/under and spread predictions
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Over/Under vs Actual Total Score
    df['actual_total'] = df['score_home'] + df['score_away']
    valid_ou = df[df['over_under_line'].notna()]
    
    axes[0].scatter(valid_ou['over_under_line'], valid_ou['actual_total'], 
                    alpha=0.4, s=20)
    axes[0].plot([30, 70], [30, 70], 'r--', label='Perfect Prediction')
    axes[0].set_xlabel('Over/Under Line')
    axes[0].set_ylabel('Actual Total Score')
    axes[0].set_title('Over/Under Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Spread vs Actual Margin
    df['actual_margin'] = df['score_home'] - df['score_away']
    valid_spread = df[df['spread_favorite'].notna()]
    
    axes[1].scatter(valid_spread['spread_favorite'], valid_spread['actual_margin'], 
                    alpha=0.4, s=20, color='green')
    axes[1].plot([-20, 20], [-20, 20], 'r--', label='Perfect Prediction')
    axes[1].set_xlabel('Point Spread (Negative = Home Favored)')
    axes[1].set_ylabel('Actual Score Margin (Home - Away)')
    axes[1].set_title('Spread vs Actual Margin', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('betting_lines_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig