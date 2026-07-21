import scipy.io
import numpy as np

mat_data = scipy.io.loadmat('D:\\0_Work\\Data run\\Data\\COIL20.mat')

X = mat_data['X']
Y = mat_data['Y']

print(f"Data shape: {X.shape}\n")

def reduceDataDimensionPCA(data,cutoff):

    #data = [m x n] array where m: no of samples and n: no of features.
    #p: no. of principle components for dim. reduction
    #pdb.set_trace()
    data = data - np.mean(data,axis=0) # substruct the mean.
    cov = np.dot(data.T,data)
    eVals,eVecs = np.linalg.eigh(cov)
    #the eigen values are returned in ascending order. Need to flip the eigen values and eigen vectors
    eVecs_flip = np.flip(eVecs,axis=1)
    eVals_flip = np.flip(eVals)
    #compute the cumulative sum of the normalized eigenvalues
    evals_sum = np.sum(eVals_flip)
    normalized_evals = eVals_flip/evals_sum
    cumulative_sum = np.cumsum(normalized_evals)
    m = np.where(cumulative_sum >= cutoff)[0][0]
    
    print('No. of eigenvectors: ',m)
    print('Max eigenvalue: ', max(eVals_flip[:m]))
    print('Min eigenvalue: ', min(eVals_flip[:m]))

    #Now project the data on the first m eigen vector
    projectedData = np.dot(data,eVecs_flip[:,0:m])
    return projectedData


pca_data = reduceDataDimensionPCA(X, 0.98)

print(f"Minimum value: {np.min(pca_data):.4f}")
print(f"Maximum value: {np.max(pca_data):.4f}")