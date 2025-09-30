# NFL Game Prediction Model

## Overview
This project builds a classification model to predict NFL game outcomes, with a focus 
on identifying cases where the model disagrees with Vegas betting lines. The system 
processes 10+ years of historical data and implements proper time-series validation 
to avoid data leakage.

## Key Features
- **25+ engineered features** including momentum indicators, rest advantages, and H2H history
- **Temporal validation** using time-based train/test splits and TimeSeriesSplit CV
- **Market comparison** benchmarking predictions against Vegas spreads
- **Comprehensive visualizations** for model evaluation and business insights

## Technical Stack
- **Data Processing:** Pandas, NumPy
- **Modeling:** Scikit-learn (Random Forest, XGBoost, Gradient Boosting)
- **Visualization:** Matplotlib, Seaborn
- **Evaluation:** ROC-AUC, Brier Score, Calibration Curves, ROI Analysis

## Results
- **51.4%** accuracy on model-Vegas disagreements (1,337 games)
- **+2.8pp** improvement over Vegas on specific matchups
- **Statistically significant** edge (p < 0.05)
- Identified spread magnitude, team win rates, and score differentials as top predictors

## Key Challenges Solved
1. **Data Leakage Prevention:** Implemented `.shift()` to ensure only historical data used
2. **Feature Engineering:** Created rolling statistics without lookahead bias
3. **Class Imbalance:** Used stratified sampling and class weights
4. **Model Calibration:** Applied probability calibration for reliable confidence scores

## Insights
- Vegas spread accounts for 13% of predictive power
- Model performs better on specific niches (division games, weather-impacted games)
- Close games (spread < 3) are hardest to predict consistently
- Ensemble methods outperform single models

## Future Improvements
- Incorporate player-level statistics and injury reports
- Build specialized models for different game contexts (playoffs, prime time)
- Implement live updating as season progresses
- Deploy as web application with real-time predictions

## Files
- `train_model.py` - Model training pipeline
- `feature_engineering.py` - Feature creation functions
- `evaluate_model.py` - Evaluation and visualization
- `vegas_comparison.py` - Market benchmark analysis
- `notebooks/` - Exploratory analysis and visualizations
