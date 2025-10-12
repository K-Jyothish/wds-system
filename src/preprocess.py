import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(file_path, window_size=60):
    # 1. Load data
    df = pd.read_csv(file_path)

    # 2. Drop DATETIME column (not useful for training)
    df = df.drop(columns=['DATETIME'])

    # 3. Separate features and labels
    X = df.drop(columns=['ATT_FLAG']).values
    y = df['ATT_FLAG'].values

    # 4. Normalize features (z-score scaling)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 5. Create sliding windows
    X_windows, y_windows = [], []
    for i in range(len(X) - window_size):
        X_windows.append(X[i:i+window_size])
        # label = attack if ANY row in window is attack
        y_windows.append(1 if np.any(y[i:i+window_size]) else 0)

    X_windows = np.array(X_windows)
    y_windows = np.array(y_windows)

    # 6. Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_windows, y_windows, test_size=0.2, random_state=42, stratify=y_windows
    )

    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
    print("Class distribution in train:", np.bincount(y_train))
    print("Class distribution in test:", np.bincount(y_test))

    return X_train, X_test, y_train, y_test, scaler

