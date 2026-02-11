"""
Base Models — GRNN-like, ELM, and BPN implementations for solar forecasting.

Author: Arvinth Srinivasasekar
"""

import numpy as np
from sklearn.linear_model import Ridge
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


class GRNNModel:
    """General Regression Neural Network — inspired model.

    Uses a radial basis function-like architecture with a single hidden layer
    where Gaussian activation approximates kernel density estimation.
    Implemented as a Keras model with custom training for simplicity.
    """

    def __init__(self, sigma: float = 0.5, n_centers: int = 100):
        self.sigma = sigma
        self.n_centers = n_centers
        self.centers = None
        self.weights = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit the GRNN model.

        Uses a subset of training points as RBF centers and solves
        the weights analytically via ridge regression.
        """
        n = min(self.n_centers, len(X))
        idx = np.random.choice(len(X), n, replace=False)
        self.centers = X[idx]

        # Compute RBF features
        H = self._rbf_features(X)

        # Solve analytically with ridge regression
        self._ridge = Ridge(alpha=1.0)
        self._ridge.fit(H, y)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        H = self._rbf_features(X)
        return self._ridge.predict(H)

    def _rbf_features(self, X: np.ndarray) -> np.ndarray:
        """Compute Gaussian RBF features."""
        diffs = X[:, np.newaxis, :] - self.centers[np.newaxis, :, :]
        dists_sq = np.sum(diffs ** 2, axis=2)
        return np.exp(-dists_sq / (2 * self.sigma ** 2))


class ELMModel:
    """Extreme Learning Machine — single hidden layer with random weights.

    The input-to-hidden weights are randomly initialised and FIXED.
    Only the hidden-to-output weights are learned (analytically).
    """

    def __init__(self, n_hidden: int = 200, activation: str = 'relu'):
        self.n_hidden = n_hidden
        self.activation = activation
        self.W_input = None
        self.b_input = None
        self.W_output = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit the ELM — random hidden weights + analytical output weights."""
        n_features = X.shape[1]

        # Random input weights (fixed)
        self.W_input = np.random.randn(n_features, self.n_hidden) * 0.5
        self.b_input = np.random.randn(self.n_hidden) * 0.1

        # Hidden layer activation
        H = self._hidden_output(X)

        # Analytical solution: W_output = pinv(H) @ y
        self.W_output = np.linalg.pinv(H) @ y

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        H = self._hidden_output(X)
        return H @ self.W_output

    def _hidden_output(self, X: np.ndarray) -> np.ndarray:
        """Compute hidden layer activations."""
        Z = X @ self.W_input + self.b_input
        if self.activation == 'relu':
            return np.maximum(0, Z)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-Z))
        else:
            return np.tanh(Z)


class BPNModel:
    """Backpropagation Network — multi-layer perceptron trained with Adam.

    A standard feedforward neural network with batch normalisation and
    dropout regularisation, trained via backpropagation.
    """

    def __init__(self, hidden_layers: list = None, dropout: float = 0.2):
        self.hidden_layers = hidden_layers or [128, 64, 32]
        self.dropout = dropout
        self.model = None
        self.history = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = 200, batch_size: int = 32,
            validation_split: float = 0.15, verbose: int = 0):
        """Train the BPN model."""
        self.model = Sequential()

        # Input layer
        self.model.add(Dense(self.hidden_layers[0], input_shape=(X.shape[1],), activation='relu'))
        self.model.add(BatchNormalization())
        self.model.add(Dropout(self.dropout))

        # Hidden layers
        for units in self.hidden_layers[1:]:
            self.model.add(Dense(units, activation='relu'))
            self.model.add(BatchNormalization())
            self.model.add(Dropout(self.dropout))

        # Output layer (regression)
        self.model.add(Dense(1, activation='linear'))

        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6),
        ]

        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=verbose,
        )

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0).flatten()
