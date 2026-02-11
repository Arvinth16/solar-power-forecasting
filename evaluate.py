"""
Evaluation & Visualisation — Solar Power Forecasting
Loads saved predictions and generates publication-quality comparison plots.

Usage:
    python evaluate.py

Author: Arvinth Srinivasasekar
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_predictions(path: str = 'predictions.npz'):
    """Load saved predictions."""
    if not os.path.exists(path):
        print("❌ Predictions file not found. Run 'python train.py' first.")
        return None
    return np.load(path)


def plot_actual_vs_predicted(y_test, predictions_dict):
    """Scatter plot: actual vs predicted for each model."""
    n_models = len(predictions_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    colors = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']

    for ax, (name, y_pred), color in zip(axes, predictions_dict.items(), colors):
        r2 = r2_score(y_test, y_pred)
        ax.scatter(y_test, y_pred, alpha=0.3, s=5, color=color)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                'r--', lw=1.5, label='Perfect')
        ax.set_xlabel('Actual Power (kW)')
        ax.set_ylabel('Predicted Power (kW)')
        ax.set_title(f'{name} (R² = {r2:.3f})')
        ax.legend()

    plt.tight_layout()
    plt.savefig('actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("📈 Saved: actual_vs_predicted.png")


def plot_time_series_comparison(y_test, predictions_dict, n_hours: int = 168):
    """Time series plot for a week of predictions."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(y_test[:n_hours], color='#1e293b', lw=2, label='Actual', alpha=0.9)

    colors = {'grnn': '#3b82f6', 'elm': '#10b981', 'bpn': '#f59e0b', 'ensemble': '#8b5cf6'}

    for name, y_pred in predictions_dict.items():
        ax.plot(y_pred[:n_hours], color=colors.get(name, '#888'),
                lw=1.2, alpha=0.7, label=name.upper())

    ax.set_xlabel('Hour')
    ax.set_ylabel('Power Output (kW)')
    ax.set_title(f'Solar Power Forecast — {n_hours}-Hour Window')
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig('time_series_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("📈 Saved: time_series_comparison.png")


def plot_error_distribution(y_test, predictions_dict):
    """Histogram of prediction errors for each model."""
    fig, axes = plt.subplots(1, len(predictions_dict), figsize=(5 * len(predictions_dict), 4))
    if len(predictions_dict) == 1:
        axes = [axes]

    colors = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']

    for ax, (name, y_pred), color in zip(axes, predictions_dict.items(), colors):
        errors = y_test - y_pred
        ax.hist(errors, bins=50, color=color, alpha=0.7, edgecolor='white')
        ax.axvline(0, color='red', linestyle='--', lw=1)
        ax.set_xlabel('Error (kW)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{name} — MAE: {mean_absolute_error(y_test, y_pred):.2f}')

    plt.tight_layout()
    plt.savefig('error_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("📈 Saved: error_distribution.png")


def print_metrics_table(y_test, predictions_dict):
    """Print a formatted comparison table."""
    print("\n" + "=" * 60)
    print(f"  {'Model':<20} {'MAE (kW)':>10} {'RMSE (kW)':>10} {'R² Score':>10}")
    print("=" * 60)

    for name, y_pred in predictions_dict.items():
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        marker = ' ⭐' if name == 'ensemble' else ''
        print(f"  {name.upper():<20} {mae:>10.2f} {rmse:>10.2f} {r2:>10.4f}{marker}")

    print("=" * 60)


def main():
    print("☀️  Solar Power Forecasting — Evaluation\n")

    data = load_predictions()
    if data is None:
        return

    y_test = data['y_test']
    predictions = {
        'grnn': data['y_pred_grnn'],
        'elm': data['y_pred_elm'],
        'bpn': data['y_pred_bpn'],
        'ensemble': data['y_pred_ensemble'],
    }

    print_metrics_table(y_test, predictions)
    plot_actual_vs_predicted(y_test, predictions)
    plot_time_series_comparison(y_test, predictions)
    plot_error_distribution(y_test, predictions)

    print("\n✅ All evaluation plots generated.")


if __name__ == '__main__':
    main()
