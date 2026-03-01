import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import add_dummy_feature

#creating the dataset for linear regression
np.random.seed(234)
m = 100
X = 2 * np.random.rand(m,1) #column vector

y = 4 + 3 * X + np.random.randn(m,1) #column vector

plt.scatter(X,y)
plt.show()

#adding the bias term to the input data
X_b = add_dummy_feature(X) #add a column of 1's to the input data
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

print("Theta best: ", theta_best)

X_new = np.array([[0], [2]])
X_new_b = add_dummy_feature(X_new)
y_pred = X_new_b @ theta_best

print("Predicted values: ", y_pred)

plt.plot(X_new, y_pred, "r-", label = "predictions")
plt.plot(X, y, "b.")
plt.show()