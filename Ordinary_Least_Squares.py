import numpy as np
import matplotlib.pyplot as plt

def get_data():
    x = np.linspace(0, 10, 50)
    y = 2 * x + 1 + np.random.normal(0, 2, 50)
    return x, y

class ols_reg:
    def __init__(self, x , y):
        self.x = x
        self.y = y
        self.x_mean = x.mean()
        self.y_mean = y.mean()

    def beta_1(self):
        numerator = (self.x - self.x_mean) * (self.y - self.y_mean)
        denominator = (self.x - self.x_mean)**2
        return numerator.sum()/denominator.sum()
    
    def beta_0(self):
        return self.y_mean-(self.beta_1()*self.x_mean)

# 클래스 밖에서 실행
x, y = get_data()
ols = ols_reg(x, y)
b1, b0 = ols.beta_1(), ols.beta_0()
fit = b1 * x + b0
plt.scatter(x, y)
plt.plot(x, fit, color='red')
plt.title('Regression OLS')
plt.xlabel('x')
plt.ylabel('y')
plt.show()