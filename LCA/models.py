# models.py (safer, robust)
import os
import joblib
import torch
from torch import nn
import pandas as pd
import numpy as np
import random
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

__all__ = ['load_model_and_data', 'compute_lca_analysis']

# Stage percentages
STAGE_PERCENTS = {
    'mining': {'primary': 0.25, 'secondary': 0.0},
    'processing': {'primary': 0.55, 'secondary': 0.45},
    'transportation': {'primary': 0.08, 'secondary': 0.10},
    'manufacturing': {'primary': 0.10, 'secondary': 0.25},
    'recycling': {'primary': 0.02, 'secondary': 0.20}
}

# LSTM model class
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# Dummy fallback model (keeps shapes similar)
class DummyModel:
    def __call__(self, x):
        # Return x squeezed to simulate a forward output (no learning)
        if hasattr(x, 'detach'):
            out = x.detach()
        else:
            out = x
        if len(out.shape) > 2:
            return out.squeeze(1)
        return out

def load_model_and_data(data_csv='materials_dataset.csv',
                        scaler_pkl='scaler.pkl',
                        features_pkl='features.pkl',
                        model_pt='lca_lstm_model.pt'):
    """
    Load dataset, features, scaler and model if present.
    Returns a dict with keys: success, error, df, features, scaler, model, materials
    """
    result = {
        'success': False,
        'error': None,
        'model': None,
        'scaler': None,
        'features': None,
        'df': None,
        'materials': []
    }

    # 1) Load dataset (prefer CSV, else try data_processing.load_dataset if available)
    try:
        if os.path.exists(data_csv):
            result['df'] = pd.read_csv(data_csv)
            result['materials'] = sorted(result['df']['Material'].unique().tolist())
            logger.info("Loaded dataset from %s", data_csv)
        else:
            # Lazy import to avoid circular dependency
            try:
                from data_processing import load_dataset
                result['df'] = load_dataset()
                if result['df'] is not None:
                    try:
                        result['df'].to_csv(data_csv, index=False)
                        logger.info("Saved extracted dataset to %s", data_csv)
                    except Exception:
                        logger.info("Could not save dataset to CSV (permission or path issue).")
                    result['materials'] = sorted(result['df']['Material'].unique().tolist())
            except ImportError as ie:
                result['error'] = f"{data_csv} not found and unable to import data_processing: {ie}"
                logger.exception("Dataset load error")
                return result
    except Exception as e:
        result['error'] = f"Dataset load error: {e}"
        logger.exception("Dataset load error")
        return result

    # 2) Load scaler & features (optional)
    try:
        if os.path.exists(scaler_pkl) and os.path.exists(features_pkl):
            result['scaler'] = joblib.load(scaler_pkl)
            result['features'] = joblib.load(features_pkl)
            logger.info("Loaded scaler and features.")
        else:
            # fallback default feature names
            result['features'] = ['gwp', 'ced', 'air_impact', 'soil_impact', 'water_impact', 'climate_impact']
            logger.info("Scaler/features not found. Using default feature list.")
    except Exception as e:
        logger.exception("Failed to load scaler/features: %s", e)
        result['features'] = ['gwp', 'ced', 'air_impact', 'soil_impact', 'water_impact', 'climate_impact']

    # 3) Load model (optional). If unavailable, use DummyModel
    try:
        if os.path.exists(model_pt) and result['features'] is not None:
            model = LSTMModel(len(result['features']), 50, len(result['features']))
            state = torch.load(model_pt, map_location='cpu')
            model.load_state_dict(state)
            model.eval()
            result['model'] = model
            logger.info("Loaded model %s", model_pt)
        else:
            logger.info("Model file not found; using DummyModel")
            result['model'] = DummyModel()
    except Exception as e:
        logger.exception("Failed to load model: %s", e)
        result['model'] = DummyModel()

    result['success'] = True
    return result

# The compute_lca_analysis and helpers (kept minimal and safe)
def compute_lca_analysis(material, cycle_num, model_data):
    """Main entry to compute LCA; expects model_data from load_model_and_data."""
    try:
        df = model_data.get('df')
        if df is None:
            return {'error': 'Dataset not loaded.'}
        # quick material lookup
        row = df[df['Material'] == material]
        if row.empty:
            return {'error': f"Material '{material}' not found."}
        row = row.iloc[0]
        # call helper to compute (you can keep your previous logic)
        # For brevity, here we perform the rule-based computation similar to your original file.
        primary_gwp = float(row.get('Primary GWP (kg CO2/kg)', 0.0))
        primary_ced = float(row.get('Primary CED (kWh/kg)', 0.0))
        primary_air = float(row.get('air_impact', 0.0))
        primary_soil = float(row.get('soil_impact', 0.0))
        primary_water = float(row.get('water_impact', 0.0))
        primary_climate = float(row.get('climate_impact', 0.0))

        if cycle_num == 0:
            total_gwp = primary_gwp
            total_ced = primary_ced
            air_impact = primary_air
            soil_impact = primary_soil
            water_impact = primary_water
            climate_impact = primary_climate
            route = 'primary'
        else:
            sec_gwp = float(row.get('Secondary GWP (kg CO2/kg)', primary_gwp * 0.3))
            sec_ced = float(row.get('Secondary CED (kWh/kg)', primary_ced * 0.3))
            increment_gwp = 0.03 * (cycle_num - 1)
            increment_ced = 0.05 * (cycle_num - 1)
            total_gwp = -(sec_gwp + increment_gwp)
            total_ced = -(sec_ced + increment_ced)
            ratio = abs(total_gwp) / primary_gwp if primary_gwp != 0 else 0.3
            air_impact = -(primary_air * ratio)
            soil_impact = -(primary_soil * ratio)
            water_impact = -(primary_water * ratio)
            climate_impact = -(primary_climate * ratio)
            route = 'secondary'

        return {
            'material': material,
            'cycle': cycle_num,
            'total_gwp': round(total_gwp, 2),
            'total_ced_kwh': round(total_ced, 2),
            'air_impact': round(air_impact, 2),
            'soil_impact': round(soil_impact, 2),
            'water_impact': round(water_impact, 2),
            'climate_impact': round(climate_impact, 2),
            'route': route
        }

    except Exception as e:
        logger.exception("compute_lca_analysis failure")
        return {'error': f"Analysis failed: {e}"}