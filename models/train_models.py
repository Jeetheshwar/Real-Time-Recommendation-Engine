import numpy as np
import pandas as pd
import pickle
import xgboost as xgb
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

def train_models():
    print("Generating synthetic data...")
    # 1. Generate Synthetic Data
    n_users = 1000
    n_items = 100
    n_interactions = 50000

    users = np.random.randint(0, n_users, size=n_interactions)
    items = np.random.randint(0, n_items, size=n_interactions)
    ratings = np.random.randint(1, 6, size=n_interactions) # Implicit feedback usually 1, but using ratings for variety

    df = pd.DataFrame({'user_id': users, 'item_id': items, 'rating': ratings})
    
    # 2. Train Matrix Factorization (Candidate Generation)
    print("Training TruncatedSVD for candidate generation...")
    user_item_matrix = df.pivot_table(index='user_id', columns='item_id', values='rating', fill_value=0)
    
    # Ensure all items present in columns
    all_items = np.arange(n_items)
    missing_items = np.setdiff1d(all_items, user_item_matrix.columns)
    for i in missing_items:
        user_item_matrix[i] = 0
    user_item_matrix = user_item_matrix[sorted(user_item_matrix.columns)]
    
    svd = TruncatedSVD(n_components=20, random_state=42)
    user_factors = svd.fit_transform(user_item_matrix)
    item_factors = svd.components_

    # Save components
    with open('../models/svd_model.pkl', 'wb') as f:
        pickle.dump({'user_factors': user_factors, 'item_factors': item_factors, 'svd': svd, 'user_item_columns': user_item_matrix.columns}, f)

    # 3. Train XGBoost (Ranking)
    print("Training XGBoost for ranking...")
    # Feature Engineering (Context + User/Item Features)
    # For simplicity, we'll use user latent factor + item latent factor as features for XGBoost
    
    # Join factors back to df
    # Map user_id to index in matrix to get factors
    user_to_idx = {u: i for i, u in enumerate(user_item_matrix.index)}
    
    X = []
    y = []
    
    for idx, row in df.iterrows():
        u = row['user_id']
        i = row['item_id']
        r = row['rating']
        
        if u in user_to_idx:
            u_idx = user_to_idx[u]
            u_vec = user_factors[u_idx] # 20 dims
            i_vec = item_factors[:, i] # 20 dims - assuming item_id corresponds to column index for simplicity
            
            # Feature vector: [user_features, item_features, dot_product]
            features = np.concatenate([u_vec, i_vec, [np.dot(u_vec, i_vec)]])
            X.append(features)
            y.append(r) # trying to predict rating/relevance
            
    X = np.array(X)
    y = np.array(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    ranker = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
    ranker.fit(X_train, y_train)
    
    with open('../models/xgb_ranker.pkl', 'wb') as f:
        pickle.dump(ranker, f)
        
    print("Models trained and saved.")

if __name__ == "__main__":
    import os
    if not os.path.exists('../models'):
        os.makedirs('../models')
    train_models()
