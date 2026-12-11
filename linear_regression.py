# linear_regression.py
"""Session-5 练习二：用梯度下降从零实现一元/多元线性回归（TDD 红-绿-重构）。

对应 practice-pytest-TDD-2.md 中所有 `______YOUR_CODE_HERE_________` 空位的填写。
"""

import numpy as np


class MyOwnLinearRegression:
    """最小二乘线性回归，使用批量梯度下降（batch gradient descent）训练。"""

    def __init__(self, learning_rate=0.001, n_iters=10000):
        self.lr = learning_rate      # 学习率（步长）
        self.n_iters = n_iters       # 迭代次数
        self.weights = None          # 权重向量，形状 (n_features,)
        self.bias = None             # 偏置（标量）

    def fit(self, X, y):
        """训练模型：X 形状 (n_samples, n_features)，y 形状 (n_samples,)。"""
        n_samples, n_features = X.shape

        # Initialize parameters（参数初始化为 0，保证梯度下降有确定的起点）
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent
        for _ in range(self.n_iters):
            # 1. Predict y using current weights and bias —— y_hat = X·w + b
            y_predicted = np.dot(X, self.weights) + self.bias

            # 2. Compute gradients (MSE derivatives) —— 损失 L = (1/n)Σ(ŷ-y)²
            #    ∂L/∂w = (2/n)·Xᵀ(ŷ-y)，∂L/∂b = (2/n)·Σ(ŷ-y)
            dw = (2 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (2 / n_samples) * np.sum(y_predicted - y)

            # 3. Update parameters —— 沿负梯度方向走一步
            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

    def predict(self, X):
        """返回预测值 ŷ = Xw + b。"""
        return np.dot(X, self.weights) + self.bias


if __name__ == "__main__":
    # 小演示：y = 3x + 2 + 噪声，看模型能否学出 3 和 2
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    y = 3.0 * X.flatten() + 2.0 + np.random.randn(100) * 0.5

    model = MyOwnLinearRegression(learning_rate=0.01, n_iters=2000)
    model.fit(X, y)
    print(f"learned weight = {model.weights[0]:.4f} (true 3.0)")
    print(f"learned bias   = {model.bias:.4f} (true 2.0)")
