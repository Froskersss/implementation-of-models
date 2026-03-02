#importing libraries
import numpy as np
import matplotlib.pyplot as plt

#dataset for linear regression
np.random.seed (9)
m = 1000
x = np.random.randn(m,1)
x = np.array(x)
y = 10 * x + 23 + 4*np.random.randn(m,1)
plt.scatter (x,y)
plt.show()
#print(y)         
class LinearRegression:

    def model(self,x,theta):
        x_ones = np.ones((m,1))
        X = np.hstack((x_ones,x))
        plt.plot(x, X @ theta, "r-", label = "predictions")
        return X @ theta

    def gradient_descent(self,x,y,theta,learning_rate,epochs):
        theta = np.zeros((2,1))
        m = len(x)
        
        # Normalize features
        x_mean = np.mean(x)
        x_std = np.std(x)
        x_normalized = (x - x_mean) / x_std
        
        x_ones = np.ones((m,1))
        X = np.hstack((x_ones,x_normalized))
        
        # Normalize y
        y_mean = np.mean(y)
        y = y - y_mean
        
        for epoch in range(epochs):
            for i in range(m):
                y_pred = X[i:i+1] @ theta
                error = y_pred - y[i:i+1]
                gradient = X[i:i+1].T @ error
                theta = theta - learning_rate * gradient
            all_pred = X @ theta
            all_error = all_pred - y
            epoch_mse = np.sum(all_error ** 2) / m
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, MSE: {epoch_mse:.6f}\n Theta: {theta}\n")
        
        self.x_mean = x_mean
        self.x_std = x_std
        self.y_mean = y_mean
        return theta
    
    def fit(self,x,y,learning_rate=0.0000001,epochs=1000000):
        self.theta = self.gradient_descent(x,y,None,learning_rate,epochs)

    def predict(self,x):
        if isinstance(x, (int, float)):
            x = np.array([[x]])
        else:
            x = np.array(x).reshape(-1, 1)
        
        # Normalize using training stats
        x_normalized = (x - self.x_mean) / self.x_std
        x_ones = np.ones((len(x), 1))
        X = np.hstack((x_ones, x_normalized))
        
        return X @ self.theta + self.y_mean
    

#creating an instance of the LinearRegression class
regressor = LinearRegression()
regressor.fit(x,y)
regressor.predict(43)


