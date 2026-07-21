import scipy.io
import numpy as np

mat_data = scipy.io.loadmat('D:\\0_Work\\Data run\\Data\\USPS.mat')

X = mat_data['X']
Y = mat_data['Y']

#data_centered = X - X.mean(axis=0)
data_centered = X - np.mean(X,axis=0)
mean_after_centering = np.mean(data_centered, axis=0)
print(mean_after_centering)
print("Minimum: ",min(mean_after_centering))
print("Maximum: ",max(mean_after_centering))