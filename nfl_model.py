import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.calibration import calibration_curve

# Set style for better plots
sns.set_style("whitegrid")
df = pd.read_csv("spreadspoke_scores(1).csv")



def train_score_margin_model(df):
    """
    Train NFL game prediction model with proper feature engineering
    """
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # Target: 1 if home win, else 0
    df["home_win"] = (df["score_home"] > df["score_away"]).astype(int)
    
    # Convert date column
    df['schedule_date'] = pd.to_datetime(df['schedule_date'])
    
    # Sort by date to ensure temporal ordering
    df = df.sort_values('schedule_date').reset_index(drop=True)
    
    # Numeric cleanup
    df["spread_favorite"] = pd.to_numeric(df["spread_favorite"], errors="coerce")
    df["over_under_line"] = pd.to_numeric(df["over_under_line"], errors="coerce")
    df["schedule_playoff"] = df["schedule_playoff"].astype(str).map({"TRUE": 1, "FALSE": 0})
    df["stadium_neutral"] = df["stadium_neutral"].astype(str).map({"TRUE": 1, "FALSE": 0})
    df["stadium_neutral"] = df["stadium_neutral"].fillna(0)
    df["schedule_playoff"] = df["schedule_playoff"].fillna(0)
    
    # Convert weather columns
    for col in ["weather_temperature", "weather_wind_mph", "weather_humidity"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # IMPORTANT: Create lagged features (using .shift() to avoid data leakage)
    # These use PAST games only
    df['home_win_streak'] = df.groupby('team_home')['home_win'].shift(1).rolling(5, min_periods=1).mean()
    df['away_win_streak'] = df.groupby('team_away')['home_win'].shift(1).rolling(5, min_periods=1).mean()
    
    # Days since last game
    df['days_since_last_game_home'] = df.groupby('team_home')['schedule_date'].diff().dt.days
    df['days_since_last_game_away'] = df.groupby('team_away')['schedule_date'].diff().dt.days
    
    # Average score differential (lagged)
    df['home_avg_score_diff'] = df.groupby('team_home')['score_home'].shift(1).rolling(5, min_periods=1).mean()
    df['away_avg_score_diff'] = df.groupby('team_away')['score_away'].shift(1).rolling(5, min_periods=1).mean()
    
    # NEW POWERFUL FEATURES:
    # Point differential (margin of victory/defeat)
    df['score_differential'] = df['score_home'] - df['score_away']
    df['home_avg_point_diff'] = df.groupby('team_home')['score_differential'].shift(1).rolling(5, min_periods=1).mean()
    df['away_avg_point_diff'] = df.groupby('team_away')['score_differential'].shift(1).rolling(5, min_periods=1).mean()
    
    # Recent form (last 3 games)
    df['home_form_L3'] = df.groupby('team_home')['home_win'].shift(1).rolling(3, min_periods=1).mean()
    df['away_form_L3'] = df.groupby('team_away')['home_win'].shift(1).rolling(3, min_periods=1).mean()
    
    # Head-to-head history
    df['matchup'] = df['team_home'].astype(str) + '_vs_' + df['team_away'].astype(str)
    df['h2h_home_wins'] = df.groupby('matchup')['home_win'].shift(1).expanding().mean()
    
    # Home field advantage specific to team
    df['home_advantage'] = df.groupby('team_home')['home_win'].shift(1).expanding().mean()
    
    # Rest advantage (difference in rest days)
    df['rest_advantage'] = df['days_since_last_game_home'] - df['days_since_last_game_away']
    
    # Division matchup indicator (if column exists)
    if 'team_home_division' in df.columns and 'team_away_division' in df.columns:
        df['same_division'] = (df['team_home_division'] == df['team_away_division']).astype(int)
    else:
        df['same_division'] = 0
    
    # Calculate historical win rates (using expanding window to avoid leakage)
    df['home_team_win_rate'] = df.groupby('team_home')['home_win'].shift(1).expanding().mean().reset_index(level=0, drop=True)
    df['away_team_win_rate'] = df.groupby('team_away')['home_win'].shift(1).expanding().mean().reset_index(level=0, drop=True)
    
    # Fill NaN values for new teams with league average
    league_avg = df['home_win'].mean()
    df['home_team_win_rate'] = df['home_team_win_rate'].fillna(league_avg)
    df['away_team_win_rate'] = df['away_team_win_rate'].fillna(league_avg)
    
    # Encode categorical columns
    label_cols = ["team_home", "team_away", "team_favorite_id"]
    encoders = {}
    for col in label_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df[[col]] = enc.fit_transform(df[[col]].astype(str))
        encoders[col] = enc
    
    # Select features
    features = [
        "spread_favorite", "over_under_line",
        "schedule_playoff", "stadium_neutral",
        "weather_temperature", "weather_wind_mph", "weather_humidity",
        "team_home", "team_away", "team_favorite_id",
        "home_win_streak", "away_win_streak",
        "days_since_last_game_home", "days_since_last_game_away",
        "home_avg_score_diff", "away_avg_score_diff",
        "same_division", "home_team_win_rate", "away_team_win_rate"
    ]
    
    # Remove rows with NaN in target
    df_clean = df.dropna(subset=['home_win'])
    
    X = df_clean[features]
    y = df_clean["home_win"]
    
    # Train and test split (temporal split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Impute missing values (fit only on training data!)
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    # Hyperparameter tuning
    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2'],
        'class_weight': ['balanced', None]
    }
    
    print("\nPerforming hyperparameter tuning...")
    rf = RandomForestClassifier(random_state=42)
    search = RandomizedSearchCV(
        rf, param_dist, 
        n_iter=20, 
        cv=5,  # Use standard CV here, or TimeSeriesSplit for time-aware CV
        scoring='roc_auc', 
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    search.fit(X_train_imputed, y_train)
    
    # Get best model
    model = search.best_estimator_
    
    print(f"\nBest parameters: {search.best_params_}")
    print(f"Best CV ROC AUC: {search.best_score_:.4f}")
    
    # Evaluate on test set
    y_pred = model.predict(X_test_imputed)
    y_prob = model.predict_proba(X_test_imputed)[:, 1]
    
    # Metrics
    print("\n=== Model Performance ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Brier Score: {brier_score_loss(y_test, y_prob):.4f}")
    
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=['Away Win', 'Home Win']))
    
    print("\n=== Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"True Negatives (Correctly predicted away wins): {cm[0,0]}")
    print(f"False Positives (Incorrectly predicted home wins): {cm[0,1]}")
    print(f"False Negatives (Incorrectly predicted away wins): {cm[1,0]}")
    print(f"True Positives (Correctly predicted home wins): {cm[1,1]}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n=== Top 10 Most Important Features ===")
    print(feature_importance.head(10))
    
    return model, imputer, encoders, X_test_imputed, y_test, y_pred, y_prob, features, df_clean

def analyze_betting_value(df_clean, model, imputer, features, X_test, y_test, y_prob):
    """
    Find games where model disagrees with Vegas spread
    """
    # Get test set from df_clean
    test_df = df_clean.iloc[-len(y_test):].copy()
    test_df['model_prob'] = y_prob
    test_df['model_pred'] = (y_prob >= 0.5).astype(int)
    
    # Vegas prediction (spread < 0 means home favored)
    test_df['vegas_pred'] = (test_df['spread_favorite'] < 0).astype(int)
    
    # Find disagreements
    disagreements = test_df[test_df['model_pred'] != test_df['vegas_pred']].copy()
    
    # How often is the model right when it disagrees?
    if len(disagreements) > 0:
        model_correct = (disagreements['model_pred'] == disagreements['home_win']).mean()
        vegas_correct = (disagreements['vegas_pred'] == disagreements['home_win']).mean()
        
        print(f"\n=== When Model Disagrees with Vegas ===")
        print(f"Number of disagreements: {len(disagreements)}")
        print(f"Model accuracy on disagreements: {model_correct:.2%}")
        print(f"Vegas accuracy on disagreements: {vegas_correct:.2%}")
        
        # Show confidence level
        avg_confidence = abs(disagreements['model_prob'] - 0.5).mean()
        print(f"Model's average confidence when disagreeing: {avg_confidence:.2%}")
        
        return disagreements
    return None

def visualize_results(y_test, y_prob, features, model):
    """
    Create visualizations for model performance
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    axes[0, 0].plot(prob_pred, prob_true, marker='o', linewidth=2, label='Model')
    axes[0, 0].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect')
    axes[0, 0].set_xlabel('Predicted Probability')
    axes[0, 0].set_ylabel('True Probability')
    axes[0, 0].set_title('Calibration Curve', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    
    axes[0, 1].barh(range(len(indices)), importances[indices], color='steelblue')
    axes[0, 1].set_yticks(range(len(indices)))
    axes[0, 1].set_yticklabels([features[i] for i in indices])
    axes[0, 1].set_xlabel('Importance')
    axes[0, 1].set_title('Top 10 Feature Importances', fontsize=14, fontweight='bold')
    axes[0, 1].invert_yaxis()
    
    # 3. Prediction Distribution
    y_pred = (y_prob >= 0.5).astype(int)
    axes[1, 0].hist(y_prob[y_test == 0], bins=30, alpha=0.5, label='Away Wins', color='red')
    axes[1, 0].hist(y_prob[y_test == 1], bins=30, alpha=0.5, label='Home Wins', color='green')
    axes[1, 0].set_xlabel('Predicted Probability of Home Win')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Predictions', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].axvline(x=0.5, color='black', linestyle='--', linewidth=1)
    
    # 4. Confusion Matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
    axes[1, 1].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('True Label')
    axes[1, 1].set_xlabel('Predicted Label')
    axes[1, 1].set_xticklabels(['Away Win', 'Home Win'])
    axes[1, 1].set_yticklabels(['Away Win', 'Home Win'])
    
    plt.tight_layout()
    plt.savefig('nfl_model_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig


def predict_game(model, imputer, encoders, features,
                 team_home, team_away, team_favorite,
                 spread_favorite, over_under_line,
                 schedule_playoff=0, stadium_neutral=0,
                 weather_temperature=70, weather_wind_mph=5, weather_humidity=50,
                 home_win_streak=0.5, away_win_streak=0.5,
                 days_since_last_game_home=7, days_since_last_game_away=7,
                 home_avg_score_diff=24, away_avg_score_diff=20,
                 same_division=0, home_team_win_rate=0.5, away_team_win_rate=0.5):
    """
    Predict the outcome of an NFL game
    """
    # Encode team names
    home_code = encoders["team_home"].transform([[team_home]])[0, 0]
    away_code = encoders["team_away"].transform([[team_away]])[0, 0]
    fav_code = encoders["team_favorite_id"].transform([[team_favorite]])[0, 0]
    
    # Create feature row (must match training feature order!)
    row = np.array([[
        spread_favorite,
        over_under_line,
        schedule_playoff,
        stadium_neutral,
        weather_temperature,
        weather_wind_mph,
        weather_humidity,
        home_code,
        away_code,
        fav_code,
        home_win_streak,
        away_win_streak,
        days_since_last_game_home,
        days_since_last_game_away,
        home_avg_score_diff,
        away_avg_score_diff,
        same_division,
        home_team_win_rate,
        away_team_win_rate
    ]])
    
    # Impute and predict
    row_imputed = imputer.transform(row)
    prediction = model.predict(row_imputed)[0]
    probability = model.predict_proba(row_imputed)[0, 1]
    
    return bool(prediction), float(probability)


# Main execution
if __name__ == "__main__":
    # Load data
    df = pd.read_csv("spreadspoke_scores(1).csv")
    
    # Train model
    model, imputer, encoders, X_test, y_test, y_pred, y_prob, features, df_clean = train_score_margin_model(df)
    
    # Visualize results
    visualize_results(y_test, y_prob, features, model)
    disagreements = analyze_betting_value(df_clean, model, imputer, features, X_test, y_test, y_prob)
    print("\n=== Disagreements where model is correct ===")
    if disagreements is not None:
        print(disagreements[disagreements['model_pred'] == disagreements['home_win']][
            ['schedule_date', 'team_home', 'team_away', 'spread_favorite', 'model_prob', 'home_win']
        ])
    else:
        print("No disagreements found.")
    
    
    # Example prediction
    print("\n=== Example Prediction ===")
    home_win, prob = predict_game(
        model, imputer, encoders, features,
        team_home="Kansas City Chiefs",
        team_away="Buffalo Bills",
        team_favorite="Kansas City Chiefs",
        spread_favorite=-3.5,
        over_under_line=52.5,
        schedule_playoff=1,
        stadium_neutral=0,
        weather_temperature=45,
        weather_wind_mph=10,
        weather_humidity=60
    )
    
    print(f"Home team (Kansas City Chiefs) wins: {home_win}")
    print(f"Probability of home win: {prob:.2%}")