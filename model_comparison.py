import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn import metrics

# ==========================================
# CONFIGURATION
# ==========================================
# By default, we use kagglehub to download the dataset automatically.
# You can also set DATA_DIR to a local path if you have the files already.
DATA_DIR = None 

def load_and_preprocess_data():
    """Load and preprocess the UNSW-NB15 dataset based on the research notebook."""
    global DATA_DIR
    
    if DATA_DIR is None:
        try:
            import kagglehub
            print("Downloading/Verifying dataset using kagglehub...")
            DATA_DIR = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
            print(f"Dataset path: {DATA_DIR}")
        except ImportError:
            print("ERROR: kagglehub not found. Please install it with 'pip install kagglehub' or set DATA_DIR to a local path.")
            return None, None
        except Exception as e:
            print(f"ERROR: Failed to download dataset: {e}")
            return None, None

    FEATURE_NAMES_FILE = os.path.join(DATA_DIR, "NUSW-NB15_features.csv")
    DATA_FILES = [
        os.path.join(DATA_DIR, f"UNSW-NB15_{i}.csv") for i in range(1, 5)
    ]

    print("Checking for dataset files...")
    if not os.path.exists(FEATURE_NAMES_FILE):
        print(f"ERROR: Could not find {FEATURE_NAMES_FILE}")
        print("Please update the DATA_DIR in the script to point to your dataset location.")
        return None, None

    # Load feature names
    feature_names = pd.read_csv(FEATURE_NAMES_FILE, encoding='cp1252')
    feature_names["Name"] = feature_names["Name"].replace("ct_src_ ltm", "ct_src_ltm")
    
    # Load and combine data
    dfs = []
    for f in DATA_FILES:
        if os.path.exists(f):
            print(f"Loading {f}...")
            part = pd.read_csv(f, header=None)
            part.columns = feature_names["Name"]
            dfs.append(part)
        else:
            print(f"Warning: {f} not found.")

    if not dfs:
        print("ERROR: No data files found.")
        return None, None

    df = pd.concat(dfs, ignore_index=True)
    print(f"Dataset loaded. Shape: {df.shape}")

    # --- Preprocessing ---
    # 1. Fill NaNs
    df["ct_flw_http_mthd"].fillna(0, inplace=True)
    df["ct_flw_http_mthd"] = df["ct_flw_http_mthd"].astype(int)
    df["is_ftp_login"] = df["is_ftp_login"].fillna(0)
    df["is_ftp_login"] = (df["is_ftp_login"] > 0).astype(int)
    df["attack_cat"].fillna("Normal", inplace=True)
    df["attack_cat"] = df["attack_cat"].str.lower().str.strip()

    # 2. Fix inconsistent attack categories
    df["attack_cat"] = df["attack_cat"].replace(
        ['fuzzers ', 'fuzzers', 'reconnaissance ', 'backdoors', 'shellcode '],
        ['fuzzers', 'fuzzers', 'reconnaissance', 'backdoor', 'shellcode']
    )

    # 3. Clean 'service' column
    df["service"] = df["service"].replace("-", "other")
    
    # 4. Clean 'ct_ftp_cmd'
    df["ct_ftp_cmd"] = df["ct_ftp_cmd"].replace([" ", "0", "1", "2", "4"], [0, 0, 1, 2, 4])

    # 5. Drop irrelevant columns
    cols_to_drop = ["srcip", "dstip", "sport", "dsport", "stcpb", "dtcpb", "Stime", "Ltime"]
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')

    # 6. Log transformation for skewed features
    log_cols = [
        'sbytes', 'dbytes', 'Spkts', 'Dpkts', 'smeansz', 'dmeansz', 'res_bdy_len',
        'sloss', 'dloss', 'dur', 'Sload', 'Dload', 'Sjit', 'Djit',
        'Sintpkt', 'Dintpkt', 'tcprtt', 'synack', 'ackdat',
        'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm',
        'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm'
    ]
    for col in log_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col])

    # 7. Categorical Encoding
    categorical_features = ["service", "state", "proto"]
    for col in categorical_features:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    # Binary Classification: Attack (1) vs Normal (0)
    X = df.drop(columns=["Label", "attack_cat"])
    y = df["Label"]

    return X, y

def evaluate_models(X, y):
    """Train and compare multiple models."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        
        # Scale for Logistic Regression
        if name == "Logistic Regression":
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_train)
            X_te = scaler.transform(X_test)
        else:
            X_tr, X_te = X_train, X_test

        model.fit(X_tr, y_train)
        duration = time.time() - start_time
        
        y_pred = model.predict(X_te)
        
        accuracy = metrics.accuracy_score(y_test, y_pred)
        f1 = metrics.f1_score(y_test, y_pred, average='macro')
        precision = metrics.precision_score(y_test, y_pred, average='macro')
        recall = metrics.recall_score(y_test, y_pred, average='macro')
        
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "F1-Score": f1,
            "Precision": precision,
            "Recall": recall,
            "Time (s)": duration
        })
        print(f"DONE. F1-Score: {f1:.4f}")

    results_df = pd.DataFrame(results)
    return results_df

if __name__ == "__main__":
    X, y = load_and_preprocess_data()
    if X is not None:
        # Use a sample for faster testing if needed
        # X, _, y, _ = train_test_split(X, y, train_size=50000, stratify=y, random_state=42)
        
        results = evaluate_models(X, y)
        print("\n--- Model Comparison Results ---")
        print(results.sort_values(by="F1-Score", ascending=False))
        
        # Save results
        results.to_csv("model_comparison_results.csv", index=False)
        print("\nResults saved to model_comparison_results.csv")
    else:
        print("\nPlease ensure the dataset files are in the specified DATA_DIR.")
