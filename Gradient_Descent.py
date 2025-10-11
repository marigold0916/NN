import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation


def get_data():
    x = np.linspace(0, 10, 50)
    y = 2 * x + 1 + np.random.normal(0, 2, 50)
    return x, y
class gd_reg:
    def __init__(self, x , y, lr):
        self.x = x
        self.y = y
        self.beta0 = 5
        self.beta1 = 2
        self.rate = lr
        
    def loss(self):
        return self.y - (self.beta1*self.x)-self.beta0
    
    def mse_(self):
        squared = np.square(self.loss())
        sse = np.sum(squared)
        return sse/100
    
    def grad(self):
        t1 = self.loss()*self.x
        sum_t1 = t1.sum()
        sum_t0 = self.loss().sum()
        grad1, grad0 = (-2/self.y.shape[0])*sum_t1, (-2/self.y.shape[0]) * sum_t0
        return grad1, grad0
    
    def gd_n(self,n):
        b1 = [self.beta1]
        b0 = [self.beta0]

        for i in range(n):
            self.beta1 = self.beta1 - (self.rate * self.grad()[0])
            self.beta0 = self.beta0 - (self.rate * self.grad()[1])
            b1.append(self.beta1)
            b0.append(self.beta0)
        return self.beta1, self.beta0 , b1 ,b0
    
    def gd_loss(self, tol):
        b1 = [self.beta1]
        b0 = [self.beta0]
        diff_b1 , diff_b0 = 100, 100
        while any(diff > tol for diff in [diff_b1, diff_b0]):
            current_b1 = self.beta1
            current_b0 = self.beta0
            self.beta1 = self.beta1 - (self.rate*self.grad()[0])
            self.beta0 = self.beta0 - (self.rate*self.grad()[1])
            diff_b1 =self.beta1 -current_b1
            diff_b0 = self.beta0 - current_b0
            b1.append(self.beta1)
            b0.append(self.beta0)
        print("MSE", self.mse_())
        print(self.beta1, self.beta0)
        return self.beta1, self.beta0, b1 , b0
    
    def gd_main(self):
        learning = 0.0001
        df = get_data()
        reg = gd_reg(df[0],df[1], learning)
        fit = reg.gd_loss(0.0001)
        fig , ax = plt.subplots()
        gd_line, = ax.plot([], [], color = 'red')
        plt.rcParams['figure.figsize'] = (10,8)
        plt.scatter(df[0], df[1])
        plt.title("Regression with Gradient Descent")
        plt.xlabel('x')
        plt.ylabel('y')

        def animation_fn(k):
            gd_line.set_xdata(df[0])
            gd_line.set_ydata(df[0]*fit[2][k]+fit[3][k])

            return gd_line
        writer_ = animation.PillowWriter(fps=10)
        animate = animation.FuncAnimation(
            fig, animation_fn, frames = np.arange(0, len(fit[2])), interval=1000
        )
        animate.save(r"C:\Users\Jeon\Documents\NN\gradient_descent.gif", writer = writer_)


model = gd_reg(np.array([0]), np.array([0]), 0.0001)  # 임시 값
model.gd_main()