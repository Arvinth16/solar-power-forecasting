"""
Training Pipeline — Solar Power Forecasting
Trains the stacking ensemble and individual base models, then saves results.

Usage:
    python train.py

Author: Arvinth Srinivasasekar
"""

import os
import sys
import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from data.preprocess import prepare_data
from models.stacking_ensemble import StackingEnsemble


def main():
    print("=" * 55)
    print("  ☀️  SOLAR POWER FORECASTING — Training Pipeline")
    print("=" * 55)

    # Load and preprocess data
    data_path = os.path.join('data', 'solar_power_data.csv')
    X_train, X_test, y_train, y_test, scaler, features = prepare_data(
        data_path=data_path if os.path.exists(data_path) else None
    )

    # Train stacking ensemble
    print("\n🔧 Training stacking ensemble...")
    ensemble = StackingEnsemble(n_folds=5, seed=42)
    ensemble.fit(X_train, y_train, verbose=True)

    # Evaluate on test set
    print("\n📊 Evaluating on test set...")
    y_pred_ensemble = ensemble.predict(X_test)
    base_preds = ensemble.predict_base(X_test)

    # Metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    print("\n" + "=" * 55)
    print(f"  {'Model':<20} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
    print("=" * 55)

    for name, preds in base_preds.items():
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        print(f"  {name.upper():<20} {mae:>8.2f} {rmse:>8.2f} {r2:>8.4f}")

    # Ensemble
    mae = mean_absolute_error(y_test, y_pred_ensemble)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
    r2 = r2_score(y_test, y_pred_ensemble)
    print(f"  {'STACKED ENSEMBLE':<20} {mae:>8.2f} {rmse:>8.2f} {r2:>8.4f}")
    print("=" * 55)

    # Save predictions for evaluation
    np.savez('predictions.npz',
             y_test=y_test,
             y_pred_ensemble=y_pred_ensemble,
             **{f'y_pred_{k}': v for k, v in base_preds.items()})

    print("\n✅ Training complete. Predictions saved to 'predictions.npz'")
    print("   Run 'python evaluate.py' for visualisations.")


if __name__ == '__main__':
    main()
