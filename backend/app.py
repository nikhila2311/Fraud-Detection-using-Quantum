# app.py
# Integrated Flask API with OCSVM + Unsupervised fallback + Quantum Kernel path
# Requires: flask, flask_cors, numpy, pandas, scikit-learn, qiskit, qiskit-machine-learning (optional for quantum)

import os
import uuid
import warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# sklearn / ML
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

warnings.filterwarnings("ignore")

# ---------------- Config ----------------
TMP = "tmp"
os.makedirs(TMP, exist_ok=True)
RNG_SEED = 42
TRAIN_NORMALS_CAP = 20000
PCA_COMPONENTS = 16
NU_LIST = [0.001, 0.005, 0.01, 0.03, 0.05]
GAMMA_LIST = ['scale', 0.01, 0.05, 0.1]
KERNEL_LIST = ['rbf', 'linear']
N_BAGS = 5
BAG_FRACTION = 0.7

app = Flask(__name__)
CORS(app)

# ---------------- Optional Quantum imports ----------------
try:
    from qiskit import Aer
    from qiskit.utils import QuantumInstance
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit_machine_learning.kernels import QuantumKernel
    QISKIT_AVAILABLE = True
except Exception:
    QISKIT_AVAILABLE = False

# ---------------- Helper utilities ----------------
def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Amount" in df.columns:
        df["Amount_log"] = np.log1p(df["Amount"])
    if "Time" in df.columns:
        hours = ((df["Time"] / 3600) % 24)
        df["Time_sin"] = np.sin(2 * np.pi * hours / 24)
        df["Time_cos"] = np.cos(2 * np.pi * hours / 24)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if c != "Amount":
            df[f"{c}_abs"] = df[c].abs()
            df[f"{c}_sq"] = df[c] * df[c]
    return df

def split_unsupervised(df: pd.DataFrame):
    normal = df[df["Class"] == 0].copy()
    fraud = df[df["Class"] == 1].copy()
    if len(fraud) == 0:
        raise RuntimeError("No fraud rows found.")
    train_normals = normal.sample(n=min(len(normal), TRAIN_NORMALS_CAP), random_state=RNG_SEED)
    remain_normals = normal.drop(train_normals.index)
    test_n = min(len(remain_normals), len(fraud))
    test_normals = remain_normals.sample(n=test_n, random_state=RNG_SEED)
    test_fraud = fraud.sample(n=test_n, random_state=RNG_SEED)
    test_df = pd.concat([test_normals, test_fraud]).sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)
    X_train = train_normals.drop(columns=["Class"]).values
    X_test = test_df.drop(columns=["Class"]).values
    y_test = test_df["Class"].values
    y_svm = np.array([1 if v == 0 else -1 for v in y_test])
    return X_train, X_test, y_test, y_svm

def preprocess(X_train, X_test, n_comp=PCA_COMPONENTS):
    pt = PowerTransformer(method="yeo-johnson")
    X_train_t = pt.fit_transform(X_train)
    X_test_t = pt.transform(X_test)
    sc = StandardScaler()
    X_train_s = sc.fit_transform(X_train_t)
    X_test_s = sc.transform(X_test_t)
    pca = PCA(n_components=min(n_comp, X_train_s.shape[1]), random_state=RNG_SEED)
    X_train_p = pca.fit_transform(X_train_s)
    X_test_p = pca.transform(X_test_s)
    return X_train_p, X_test_p, pt, sc, pca

def train_bagged_ocsvm(Xp):
    rng = np.random.default_rng(RNG_SEED)
    models = []
    n = Xp.shape[0]
    bag_size = max(10, int(BAG_FRACTION * n))
    for b in range(N_BAGS):
        idx = rng.choice(n, bag_size, replace=True)
        bag = Xp[idx]
        for kernel in KERNEL_LIST:
            for nu in NU_LIST:
                for gamma in GAMMA_LIST:
                    clf = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
                    clf.fit(bag)
                    models.append(clf)
    return models

def ensemble_scores(models, Xt):
    all_scores = [m.decision_function(Xt) for m in models]
    S = np.vstack(all_scores)
    # normalize per-model and average
    S_norm = np.zeros_like(S)
    for i, row in enumerate(S):
        mn, mx = row.min(), row.max()
        if mx - mn <= 1e-12:
            S_norm[i] = 0.0
        else:
            S_norm[i] = (row - mn) / (mx - mn)
    return S_norm.mean(axis=0)

# ---------------- Quantum helper ----------------
def run_quantum_kernel_on_numeric(X_train, X_test, n_qubits=6, shots=256):
    """
    Unsupervised anomaly scoring using quantum kernel similarity.
    Returns normalized (0..1) normality scores (higher = more normal).
    """
    if not QISKIT_AVAILABLE:
        raise RuntimeError("Qiskit not available on server")

    from sklearn.decomposition import PCA
    n_feats = X_train.shape[1]
    use_dim = min(n_qubits, n_feats)
    pca = PCA(n_components=use_dim, random_state=RNG_SEED)
    Xtr = pca.fit_transform(X_train)
    Xte = pca.transform(X_test)

    feature_map = ZZFeatureMap(feature_dimension=use_dim, reps=1, entanglement="linear")
    backend = Aer.get_backend("aer_simulator_statevector")
    qi = QuantumInstance(backend, shots=shots)

    qkernel = QuantumKernel(feature_map=feature_map, quantum_instance=qi)
    K_train = qkernel.evaluate(x_vec=Xtr)           # (n_train, n_train)
    K_test = qkernel.evaluate(x_vec=Xte, y_vec=Xtr) # (n_test, n_train)

    # Normality: similarity to average training normal
    train_sim = K_train.mean(axis=0)
    test_sim = K_test.mean(axis=1)

    mn, mx = float(test_sim.min()), float(test_sim.max())
    denom = mx - mn if mx - mn > 1e-12 else 1.0
    norm = (test_sim - mn) / denom
    return norm  # higher == normal

# ---------------- Flask routes ----------------
@app.route("/", methods=["GET"])
def home():
    return "Backend is running", 200

@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"error": f"CSV read error: {str(e)}"}), 400
    file_id = str(uuid.uuid4())
    path = os.path.join(TMP, f"{file_id}.csv")
    df.to_csv(path, index=False)
    cols = [{"name": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum())} for c in df.columns]
    return jsonify({"file_id": file_id, "rows": len(df), "cols": len(df.columns), "columns": cols})

@app.route("/run", methods=["POST"])
def run():
    body = request.json or {}
    file_id = body.get("file_id")
    mode = body.get("mode", "auto")  # "auto" | "ocsvm" | "unsupervised" | "quantum"
    if not file_id:
        return jsonify({"error": "file_id required"}), 400
    path = os.path.join(TMP, f"{file_id}.csv")
    if not os.path.exists(path):
        return jsonify({"error": "file not found"}), 404
    df = pd.read_csv(path)

    # Try quantum mode first if requested
    if mode == "quantum":
        if not QISKIT_AVAILABLE:
            return jsonify({"error": "qiskit not installed on server"}), 500
        X = df.select_dtypes(include=[np.number]).fillna(0).values
        if X.shape[1] == 0:
            return jsonify({"error": "no numeric features to run quantum on"}), 400
        # choose training normals
        if "Class" in df.columns:
            normals = df[df["Class"] == 0].select_dtypes(include=[np.number]).fillna(0).values
            if len(normals) < 10:
                normals = X[: min(len(X), 200)]
        else:
            normals = X[: min(len(X), 200)]
        try:
            q_scores = run_quantum_kernel_on_numeric(normals, X, n_qubits=6, shots=256)
        except Exception as e:
            return jsonify({"error": f"quantum error: {str(e)}"}), 500
        df_out = df.copy()
        df_out["_anomaly_score"] = q_scores  # higher=normal
        out_name = f"{file_id}_pred_quantum.csv"
        out_path = os.path.join(TMP, out_name)
        df_out.to_csv(out_path, index=False)
        return jsonify({"mode": "quantum", "rows": len(df), "out_file": out_name})

    # If ocsvm requested and dataset has Class -> run ocsvm pipeline
    if mode == "ocsvm" and "Class" in df.columns:
        try:
            df_e = feature_engineer(df)
            X_train, X_test, y_test_orig, y_test_svm = split_unsupervised(df_e)
            X_train_p, X_test_p, pt, scaler, pca = preprocess(X_train, X_test)
            models = train_bagged_ocsvm(X_train_p)
            S_raw = np.vstack([m.decision_function(X_test_p) for m in models])
            # ensemble avg normalized
            S_norm = np.zeros_like(S_raw)
            for i, row in enumerate(S_raw):
                mn, mx = row.min(), row.max()
                S_norm[i] = 0.0 if mx - mn <= 1e-12 else (row - mn) / (mx - mn)
            S_avg = S_norm.mean(axis=0)
            # For full df scoring retrain simple pipeline on numeric cols roughly
            X_full = df_e.drop(columns=['Class']).select_dtypes(include=[np.number]).fillna(0).values
            Xf_t = PowerTransformer(method='yeo-johnson').fit_transform(X_full)
            Xf_s = StandardScaler().fit_transform(Xf_t)
            pca_full = PCA(n_components=min(PCA_COMPONENTS, Xf_s.shape[1]), random_state=RNG_SEED).fit(Xf_s)
            Xf_p = pca_full.transform(Xf_s)
            # score each model on full data and average normalized
            Slist = [m.decision_function(Xf_p) for m in models]
            Smat = np.vstack(Slist)
            Snorm = np.zeros_like(Smat)
            for i in range(Smat.shape[0]):
                s = Smat[i]; mn, mx = s.min(), s.max()
                Snorm[i] = 0.0 if mx - mn <= 1e-12 else (s - mn) / (mx - mn)
            avg_scores_full = Snorm.mean(axis=0)
            df_out = df.copy()
            df_out["_anomaly_score"] = avg_scores_full
            out_name = f"{file_id}_pred_ocsvm.csv"
            out_path = os.path.join(TMP, out_name)
            df_out.to_csv(out_path, index=False)
            return jsonify({"mode":"ocsvm","rows":len(df),"out_file":out_name})
        except Exception as e:
            return jsonify({"error": f"ocsvm error: {str(e)}"}), 500

    # Otherwise fallback to simple unsupervised (IsolationForest) on numeric cols
    try:
        X = df.select_dtypes(include=[np.number]).fillna(0)
        if X.shape[1] == 0:
            return jsonify({"error":"no numeric features to run unsupervised on"}), 400
        iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=RNG_SEED)
        iso.fit(X)
        scores = iso.decision_function(X)  # higher = more normal
        df_out = df.copy()
        df_out["_anomaly_score"] = scores
        out_name = f"{file_id}_pred.csv"
        out_path = os.path.join(TMP, out_name)
        df_out.to_csv(out_path, index=False)
        return jsonify({"mode":"unsupervised","rows":len(df),"out_file":out_name})
    except Exception as e:
        return jsonify({"error": f"processing error: {str(e)}"}), 500

@app.route("/results/<file_id>", methods=["GET"])
def get_results(file_id):
    # prefer quantum/ocsvm/pred files in that order
    candidates = [
        os.path.join(TMP, f"{file_id}_pred_quantum.csv"),
        os.path.join(TMP, f"{file_id}_pred_ocsvm.csv"),
        os.path.join(TMP, f"{file_id}_pred.csv"),
        os.path.join(TMP, f"{file_id}.csv")
    ]
    path = None
    for p in candidates:
        if os.path.exists(p):
            path = p
            break
    if not path:
        return jsonify({"error": "file not found"}), 404

    try:
        df = pd.read_csv(path)
    except Exception as e:
        return jsonify({"error": f"read error: {str(e)}"}), 500

    if "_anomaly_score" not in df.columns:
        return jsonify({"error":"no _anomaly_score column found", "rows": len(df)}), 400

    scores = df["_anomaly_score"].astype(float).values
    smin, smax = float(scores.min()), float(scores.max())
    denom = smax - smin if smax - smin > 1e-12 else 1.0
    norm = (scores - smin) / denom
    THRESH = 0.3

    df["predicted"] = ["Fraud" if n < THRESH else "Normal" for n in norm]
    df["confidence"] = [round(float(max(0.0, (THRESH - n)/THRESH) if n < THRESH else float(max(0.0, (n - THRESH)/(1.0 - THRESH)))),4) for n in norm]

    # compute metrics if ground truth present
    metrics = {}
    if "Class" in df.columns:
        try:
            y_true = df["Class"].astype(int).values
            y_pred = np.array([1 if p=="Fraud" else 0 for p in df["predicted"].values])
            metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
            metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
            metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
            metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            metrics["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
            if len(np.unique(y_true)) == 2:
                try:
                    metrics["auc"] = float(roc_auc_score(y_true, 1.0 - norm))  # higher -> fraud positive
                except Exception:
                    metrics["auc"] = None
            else:
                metrics["auc"] = None
        except Exception as e:
            metrics["error"] = str(e)

    # Build results payload (be careful for huge files)
    MAX_RETURN = None  # set to integer to limit results returned
    if MAX_RETURN:
        df_out = df.head(MAX_RETURN)
    else:
        df_out = df

    show_cols = [c for c in df_out.columns]
    results_list = []
    for _, row in df_out.iterrows():
        rowd = {c: (None if pd.isna(row[c]) else row[c]) for c in show_cols}
        results_list.append(rowd)

    return jsonify({
        "file_id": file_id,
        "rows": int(len(df)),
        "returned_rows": len(results_list),
        "score_min": smin,
        "score_max": smax,
        "threshold": THRESH,
        "metrics": metrics,
        "columns": show_cols,
        "results": results_list
    })

@app.route("/score", methods=["POST"])
def score_single():
    try:
        body = request.json or {}
        tx = body.get("transaction")
        file_id = body.get("file_id")
        if not isinstance(tx, dict):
            return jsonify({"error":"transaction must be an object"}), 400

        # find dataset to train on
        if file_id:
            ds_path = os.path.join(TMP, f"{file_id}.csv")
            if not os.path.exists(ds_path):
                return jsonify({"error":"provided file_id not found"}), 404
        else:
            candidates = [p for p in os.listdir(TMP) if p.endswith(".csv") and not p.endswith("_pred.csv")]
            if not candidates:
                return jsonify({"error":"no uploaded dataset found; upload a CSV first"}), 400
            ds_path = max([os.path.join(TMP,p) for p in candidates], key=os.path.getmtime)

        df = pd.read_csv(ds_path)
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        if len(numeric_cols) == 0:
            return jsonify({"error":"no numeric columns in dataset to train model"}), 400

        X = df[numeric_cols].fillna(0).values
        tx_row = []
        for c in numeric_cols:
            val = tx.get(c)
            if val is None:
                if c.lower() in ["amount", "amt"]:
                    val = tx.get("amount") or tx.get("Amount")
                elif c.lower() in ["time", "timestamp"]:
                    val = tx.get("timestamp") or tx.get("Time")
                else:
                    val = 0
            try:
                tx_row.append(float(val))
            except Exception:
                tx_row.append(0.0)
        X_tx = np.array(tx_row).reshape(1, -1)

        # Quick IsolationForest scoring for single transaction (fast)
        iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=RNG_SEED)
        iso.fit(X)
        train_scores = iso.decision_function(X)
        tx_score = iso.decision_function(X_tx)[0]
        mn, mx = float(train_scores.min()), float(train_scores.max())
        denom = (mx - mn) if (mx - mn) > 1e-12 else 1.0
        nscore = float((tx_score - mn) / denom)
        THRESH = 0.3
        predicted = "Fraud" if nscore < THRESH else "Normal"
        confidence = float(max(0.0, (THRESH - nscore)/THRESH) if predicted=="Fraud" else float(max(0.0, (nscore - THRESH)/(1.0-THRESH))))
        return jsonify({
            "score": float(tx_score),
            "nscore": round(float(nscore),4),
            "predicted": predicted,
            "confidence": round(float(confidence),4),
            "used_dataset": os.path.basename(ds_path)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/batch-score", methods=["POST"])
def batch_score():
    try:
        rows = request.json.get("rows")
        if not rows or len(rows) == 0:
            return jsonify({"error": "No rows provided"}), 400
        df = pd.DataFrame(rows)
        X = df.select_dtypes(include=[np.number]).fillna(0)
        if X.shape[1] == 0:
            return jsonify({"error": "No numeric columns"}), 400
        iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=RNG_SEED)
        iso.fit(X)
        scores = iso.decision_function(X)
        smin, smax = float(scores.min()), float(scores.max())
        denom = smax - smin if smax - smin > 1e-12 else 1.0
        norm = (scores - smin) / denom
        THRESH = 0.3
        results = []
        for i, row in df.iterrows():
            nscore = float(norm[i])
            predicted = "Fraud" if nscore < THRESH else "Normal"
            confidence = ( (THRESH - nscore)/THRESH if predicted=="Fraud" else (nscore - THRESH)/(1-THRESH) )
            confidence = float(max(0.0, min(confidence, 1.0)))
            results.append({ **row.to_dict(), "predicted": predicted, "confidence": round(confidence,4) })
        return jsonify({"rows": len(results), "results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download/<filename>", methods=["GET"])
def download(filename):
    path = os.path.join(TMP, filename)
    if not os.path.exists(path):
        return jsonify({"error":"file not found"}), 404
    return send_file(path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
