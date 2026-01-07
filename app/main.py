import pickle
import numpy as np
import redis
import time
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI()

# Setup Prometheus
Instrumentator().instrument(app).expose(app)

# Redis Connection
r = redis.Redis(host='localhost', port=6379, db=0)

# Load Models
print("Loading models...")
try:
    # Resolve path relative to this file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    models_dir = os.path.join(project_root, 'models')
    
    svd_path = os.path.join(models_dir, 'svd_model.pkl')
    xgb_path = os.path.join(models_dir, 'xgb_ranker.pkl')
    
    with open(svd_path, 'rb') as f:
        svd_data = pickle.load(f)
        user_factors = svd_data['user_factors']
        item_factors = svd_data['item_factors']

    with open(xgb_path, 'rb') as f:
        xgb_ranker = pickle.load(f)
    print("Models loaded.")
except FileNotFoundError as e:
    print(f"Models not found at expected path: {e}")
    user_factors = None
    item_factors = None
    xgb_ranker = None

class RecommendationRequest(BaseModel):
    user_id: int

@app.get("/recommend/{user_id}")
async def recommend(user_id: int):
    start_time = time.time()
    
    if xgb_ranker is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # 1. Fetch User Features (Real-time from Redis)
    # real_time_history = r.lrange(f"user:user_{user_id}:history", 0, 10) # Just an example if we used it
    
    # For this simplified demo, we assume user_id connects to our static SVD matrix
    # In a real app, you might look up the user's latest embedding or recompute it based on Redis history
    
    # Mock lookup in our pre-trained table
    if user_id >= len(user_factors):
        # Cold start / unknown user
        # Return popular items (omitted for brevity, returning random)
        return {"user_id": user_id, "recommendations": [], "status": "new_user"}

    u_vec = user_factors[user_id] 
    
    # 2. Candidate Generation (Dot product with all items)
    # Calculate scores for all items via simple dot product
    # (u_vec . item_factors)
    # item_factors shape: (n_components, n_items)
    
    # Scores shape: (n_items,)
    initial_scores = np.dot(u_vec, item_factors)
    
    # Get top 50 candidates
    candidate_indices = np.argsort(initial_scores)[::-1][:50]
    
    # 3. Re-ranking with XGBoost
    # Prepare features for candidates: [u_vec, i_vec, dot_product]
    
    features_batch = []
    valid_candidates = []
    
    for i_idx in candidate_indices:
        i_vec = item_factors[:, i_idx]
        dot_prod = initial_scores[i_idx]
        feat = np.concatenate([u_vec, i_vec, [dot_prod]])
        features_batch.append(feat)
        valid_candidates.append(i_idx)
        
    X_candidates = np.array(features_batch)
    
    # Predict scores
    rerank_scores = xgb_ranker.predict(X_candidates)
    
    # Sort by new scores
    final_ranking_indices = np.argsort(rerank_scores)[::-1][:5]
    top_items = [int(valid_candidates[idx]) for idx in final_ranking_indices]
    
    latency = (time.time() - start_time) * 1000
    
    return {
        "user_id": user_id,
        "recommendations": top_items,
        "latency_ms": latency
    }

@app.get("/health")
def health():
    return {"status": "ok"}
