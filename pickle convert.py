import pickle
import scipy.io
import pandas as pd

# Load data
with open(r'd:\0_Work\Data run\Data\MNISTTestData_Org.p', 'rb') as f:
    X = pickle.load(f)

# Load labels
with open(r'd:\0_Work\Data run\Data\MNISTTestLabel_Org.p', 'rb') as f:
    Y = pickle.load(f)

print(X.shape)
print(Y.shape) 

## Save to .mat file
scipy.io.savemat('mnist10k.mat', {'X': X, 'Y': Y})