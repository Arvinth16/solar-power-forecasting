"""
Stacking Ensemble — combines GRNN, ELM, and BPN predictions with a
Ridge Regression meta-learner for robust solar power forecasting.

Author: Arvinth Srinivasasekar
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from models.base_models import GRNNModel, ELMModel, BPNModel


class StackingEnsemble:
    """Stacking ensemble that trains base models with K-Fold cross-validation
    and combines their out-of-fold predictions using a Ridge meta-learner.
    """

    def __init__(self, n_folds: int = 5, seed: int = 42):
        self.n_folds = n_folds
        self.seed = seed

        # Base models
        self.base_models = {
            'grnn': GRNNModel(sigma=0.5, n_centers=200),
            'elm':  ELMModel(n_hidden=300, activation='relu'),
            'bpn':  BPNModel(hidden_layers=[128, 64, 32], dropout=0.2),
        }

        # Meta-learner
        self.meta_learner = Ridge(alpha=1.0)

        # Fitted models per fold
        self._fitted_models = {name: [] for name in self.base_models}

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        """Train base models with K-Fold and fit the meta-learner.

        Args:
            X: Training features (n_samples, n_features)
            y: Training target (n_samples,)
            verbose: Print progress
        """
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        oof_predictions = np.zeros((len(X), len(self.base_models)))

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            if verbose:
                print(f"\n  📂 Fold {fold_idx + 1}/{self.n_folds}")

            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold = y[train_idx]

            for col_idx, (name, base_model) in enumerate(self.base_models.items()):
                if verbose:
                    print(f"    Training {name.upper()}...", end=" ")

                # Create a fresh model instance for this fold
                model = self._create_fresh_model(name)
                model.fit(X_train_fold, y_train_fold)

                # Out-of-fold predictions
                oof_preds = model.predict(X_val_fold)
                oof_predictions[val_idx, col_idx] = oof_preds

                # Save fitted model
                self._fitted_models[name].append(model)

                if verbose:
                    print("✅")

        # Fit meta-learner on out-of-fold predictions
        if verbose:
            print("\n  🔗 Training meta-learner (Ridge)...")
        self.meta_learner.fit(oof_predictions, y)

        if verbose:
            print("  ✅ Stacking ensemble trained successfully")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions by averaging base model outputs across folds,
        then applying the meta-learner.

        Args:
            X: Test features (n_samples, n_features)

        Returns:
            Final ensemble predictions
        """
        base_preds = np.zeros((len(X), len(self.base_models)))

        for col_idx, (name, models) in enumerate(self._fitted_models.items()):
            # Average predictions across all folds
            fold_preds = np.array([m.predict(X) for m in models])
            base_preds[:, col_idx] = fold_preds.mean(axis=0)

        return self.meta_learner.predict(base_preds)

    def predict_base(self, X: np.ndarray) -> dict:
        """Get individual base model predictions (averaged across folds).

        Returns:
            Dict mapping model name to predictions array
        """
        results = {}
        for name, models in self._fitted_models.items():
            fold_preds = np.array([m.predict(X) for m in models])
            results[name] = fold_preds.mean(axis=0)
        return results

    def _create_fresh_model(self, name: str):
        """Create a fresh (untrained) copy of a base model."""
        if name == 'grnn':
            return GRNNModel(sigma=0.5, n_centers=200)
        elif name == 'elm':
            return ELMModel(n_hidden=300, activation='relu')
        elif name == 'bpn':
            return BPNModel(hidden_layers=[128, 64, 32], dropout=0.2)
        else:
            raise ValueError(f"Unknown model: {name}")
