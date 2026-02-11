"""
Data Preprocessing — Solar Power Forecasting
Generates synthetic solar power data (or loads a CSV) and applies feature
engineering including cyclical time encoding and normalisation.

Author: Arvinth Srinivasasekar
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def generate_synthetic_data(n_samples: int = 8760, seed: int = 42) -> pd.DataFrame:
    """Generate one year of hourly synthetic solar power data.

    Simulates realistic patterns: diurnal cycle, seasonal variation,
    weather variability, and physical constraints.

    Args:
        n_samples: Number of hourly records (8760 = 1 year)
        seed: Random seed for reproducibility

    Returns:
        DataFrame with features and target (power_output_kw)
    """
    np.random.seed(seed)
    hours = np.arange(n_samples)
    hour_of_day = hours % 24
    day_of_year = (hours // 24) % 365
    month = (day_of_year // 30).clip(0, 11) + 1

    # Solar irradiance: peaks at noon, zero at night, seasonal variation
    solar_peak = 800 + 200 * np.sin(2 * np.pi * (day_of_year - 80) / 365)  # Seasonal
    diurnal = np.clip(np.sin(np.pi * (hour_of_day - 6) / 12), 0, 1)       # Day-only
    cloud_effect = np.random.beta(5, 2, n_samples)                          # Cloud variability
    irradiance = solar_peak * diurnal * cloud_effect
    irradiance = np.clip(irradiance, 0, 1200)

    # Temperature: correlated with irradiance + noise
    temperature = 15 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + \
                  5 * diurnal + np.random.normal(0, 2, n_samples)

    # Humidity: inversely correlated with temperature
    humidity = 60 - 0.5 * temperature + np.random.normal(0, 8, n_samples)
    humidity = np.clip(humidity, 10, 100)

    # Wind speed: random with slight seasonal pattern
    wind_speed = 3 + 2 * np.sin(2 * np.pi * day_of_year / 365) + \
                 np.random.exponential(1.5, n_samples)
    wind_speed = np.clip(wind_speed, 0, 25)

    # Cloud cover: derived from cloud_effect
    cloud_cover = 1 - cloud_effect

    # Atmospheric pressure
    pressure = 1013 + 10 * np.sin(2 * np.pi * day_of_year / 365) + \
               np.random.normal(0, 3, n_samples)

    # Power output: primarily driven by irradiance, reduced by temperature and clouds
    panel_efficiency = 0.18 - 0.0005 * (temperature - 25)  # Efficiency drops with heat
    panel_area = 100  # m²
    power = irradiance * panel_efficiency * panel_area / 1000  # kW
    power = np.clip(power, 0, None) + np.random.normal(0, 0.3, n_samples)
    power = np.clip(power, 0, None)

    df = pd.DataFrame({
        'hour': hour_of_day,
        'month': month,
        'temperature': np.round(temperature, 1),
        'solar_irradiance': np.round(irradiance, 1),
        'humidity': np.round(humidity, 1),
        'wind_speed': np.round(wind_speed, 1),
        'cloud_cover': np.round(cloud_cover, 3),
        'pressure': np.round(pressure, 1),
        'power_output_kw': np.round(power, 2),
    })

    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode cyclical time features (hour, month) as sin/cos pairs."""
    df = df.copy()

    # Hour encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Month encoding
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Drop raw cyclical columns
    df = df.drop(columns=['hour', 'month'])

    return df


def prepare_data(data_path: str = None, test_size: float = 0.2, seed: int = 42):
    """Load and prepare data for model training.

    Args:
        data_path: Path to CSV file. If None, generates synthetic data.
        test_size: Fraction of data for testing
        seed: Random seed

    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        print("📊 Generating synthetic solar power data (8,760 hourly records)...")
        df = generate_synthetic_data(seed=seed)

        # Save for reproducibility
        save_path = os.path.join(os.path.dirname(__file__), 'solar_power_data.csv')
        df.to_csv(save_path, index=False)
        print(f"   Saved to {save_path}")

    # Feature engineering
    df = add_cyclical_features(df)

    # Split features and target
    feature_cols = [c for c in df.columns if c != 'power_output_kw']
    X = df[feature_cols].values
    y = df['power_output_kw'].values

    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split (time-ordered, not shuffled)
    split_idx = int(len(X_scaled) * (1 - test_size))
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"   Train: {len(X_train)}, Test: {len(X_test)}, Features: {len(feature_cols)}")

    return X_train, X_test, y_train, y_test, scaler, feature_cols


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, scaler, features = prepare_data()
    print(f"\n✅ Data ready — Features: {features}")
