import os
import pickle
import pytest
import numpy as np

MODELS_DIR = "models"
SVD_MODEL_PATH = os.path.join(MODELS_DIR, "svd_model.pkl")
XGB_MODEL_PATH = os.path.join(MODELS_DIR, "xgb_ranker.pkl")

def test_models_exist():
    """Verify that model artifacts have been created."""
    assert os.path.exists(SVD_MODEL_PATH), "SVD model file missing"
    assert os.path.exists(XGB_MODEL_PATH), "XGBoost model file missing"

def test_svd_model_loading():
    """Verify SVD model structure contains expected keys."""
    if not os.path.exists(SVD_MODEL_PATH):
        pytest.skip("SVD model not found")
        
    with open(SVD_MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
        
    assert 'user_factors' in data
    assert 'item_factors' in data
    assert isinstance(data['user_factors'], np.ndarray)
    assert isinstance(data['item_factors'], np.ndarray)
    
    # Check dimensions (based on training config)
    # 1000 users, 20 latent factors
    assert data['user_factors'].shape[0] == 1000
    assert data['user_factors'].shape[1] == 20 

def test_xgb_model_loading():
    """Verify XGBoost model can be loaded."""
    if not os.path.exists(XGB_MODEL_PATH):
        pytest.skip("XGBoost model not found")
        
    with open(XGB_MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
        
    # Check it's an XGB object or similar
    assert hasattr(model, "predict"), "Loaded object should have a predict method"
