"""
=============================================
Wasserstein Discriminant Analysis (WDA)
Evaluation on COIL-20 dataset with custom PCA
=============================================
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy.io import loadmat
import time
from WDAeig import wda_eig
from WDAgd import wda_gd
from WDAnepv import wda_nepv

TF_ENABLE_ONEDNN_OPTS = 0

def load_coil20(data_path):
    """
    Load COIL-20 dataset from .mat file
    
    Parameters
    ----------
    data_path : str, optional
        Path to the coil20.mat file
        
    Returns
    -------
    X : ndarray, shape (n_samples, n_features)
        Data matrix
    y : ndarray, shape (n_samples,)
        Labels
    """
    import scipy.io
    
    mat_data = scipy.io.loadmat(data_path)

    X = mat_data['X']
    y = mat_data['Y']
    return X, y

def reduceDataDimensionPCA(data, cutoff):
    """
    Custom PCA implementation with variance cutoff
    
    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
        Input data
    cutoff : float
        Cumulative variance cutoff threshold (0-1)
        
    Returns
    -------
    projectedData : ndarray, shape (n_samples, n_components)
        Projected data
    components : ndarray, shape (n_features, n_components)
        Principal components
    """
    data = data - np.mean(data, axis=0)
    cov = np.dot(data.T, data)
    eVals, eVecs = np.linalg.eigh(cov)

    eVecs_flip = np.flip(eVecs, axis=1)
    eVals_flip = np.flip(eVals)

    evals_sum = np.sum(eVals_flip)
    normalized_evals = eVals_flip / evals_sum
    cumulative_sum = np.cumsum(normalized_evals)
    
    m = np.where(cumulative_sum >= cutoff)[0][0] + 1
    print(f'No. of eigenvectors selected: {m} ({(cumulative_sum[m-1]*100):.1f}% variance explained)')
    
    projectedData = np.dot(data, eVecs_flip[:, 0:m])
    components = eVecs_flip[:, 0:m]
    
    return projectedData, components

def evaluate_wda(X_train, X_test, y_train, y_test, method='eig', reg=0.1, k=10, maxiter=100):
    """
    Evaluate WDA algorithm on given data with proper PCA initialization
    """
    num_classes = len(np.unique(y_train))
    p = num_classes - 1
    print(f"Using reduced dimension: {p} (num_classes - 1)")
    
    # Perform PCA with 98% variance explained
    _, components = reduceDataDimensionPCA(X_train, cutoff=0.98)
    
    # Ensure we don't request more components than available
    p = min(p, components.shape[1])
    print(f"Actual reduced dimension used: {p}")
    
    # Take first p components for initialization
    P0 = components[:, :p]
    
    # Verify P0 dimensions
    if P0.ndim != 2:
        P0 = P0.reshape(-1, p)
    
    start_time = time.time()
    
    
    if method == 'eig':
        Popt, proj, WDA_Val, PROJ, Sub_Err = wda_eig(
            X_train, y_train, p, reg, P0, Breg=1e-6, k=k, maxiter=maxiter, verbose=0)
    elif method == 'gd':
        Popt, proj, Itr, PROJ = wda_gd(
            X_train, y_train, p, reg, P0, k=k, maxiter=maxiter, verbosity=0)
    elif method == 'nepv':
        Popt, proj, WDA_Val, PROJ, Sub_Err = wda_nepv(
            X_train, y_train, p, reg, P0, Breg=1e-6, k=k, maxitr=maxiter, tol=1e-5)
    else:
        raise ValueError("Invalid method. Choose 'eig', 'gd', or 'nepv'.")
    
    # Project data
    X_train_proj = proj(X_train)
    X_test_proj = proj(X_test)
    
    
    # Train 1-NN classifier
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X_train_proj, y_train)
    y_pred = knn.predict(X_test_proj)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy, time.time() - start_time
    

def main():
    n_runs = 20
    test_size = 0.5
    reg = 0.1
    k = 10
    maxiter = 100
    
    try:
        # Define path once, use raw string or forward slashes for compatibility
        data_file_path = r'D:\\0_Work\\Data run\\Data\\COIL20.mat'
        X, y = load_coil20(data_file_path)

        # --- FIX: Flatten the label array ---
        # This converts y from shape (n, 1) to (n,), which is expected by the WDA functions.
        y = y.ravel()
        num_classes = len(np.unique(y))
        print(f"Loaded COIL-20 data: {X.shape[0]} samples, {X.shape[1]} features, {num_classes} classes")
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        return
    
    results = {
        'eig': {'accuracies': [], 'times': []},
        'gd': {'accuracies': [], 'times': []},
        'nepv': {'accuracies': [], 'times': []}
    }
    
    for run in range(n_runs):
        print(f"\nRun {run+1}/{n_runs}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=run)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        for method in ['eig', 'gd', 'nepv']:
            try:
                acc, t = evaluate_wda(
                    X_train, X_test, y_train, y_test, 
                    method=method, reg=reg, k=k, maxiter=maxiter)
                
                results[method]['accuracies'].append(acc)
                results[method]['times'].append(t)
                
                print(f"{method.upper()}: Accuracy = {acc:.4f}, Time = {t:.2f}s")
            except Exception as e:
                print(f"Error in {method.upper()}: {str(e)}")
                results[method]['accuracies'].append(0)
                results[method]['times'].append(0)
    
    print("\nFinal Results:")
    print("="*50)
    for method in ['eig', 'gd', 'nepv']:
        acc_mean = np.mean(results[method]['accuracies'])
        acc_std = np.std(results[method]['accuracies'])
        time_mean = np.mean(results[method]['times'])
        time_std = np.std(results[method]['times'])
        
        print(f"{method.upper()}:")
        print(f"  Accuracy: {acc_mean:.4f} ± {acc_std:.4f}")
        print(f"  Time: {time_mean:.2f}s ± {time_std:.2f}s")
        print("-"*50)

if __name__ == "__main__":
    # First install required packages
    try:
        import autograd
    except ImportError:
        print("Installing required packages...")
        import subprocess
        subprocess.check_call(["pip", "install", "autograd", "pymanopt"])
    
    main()