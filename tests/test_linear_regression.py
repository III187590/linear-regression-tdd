# tests/test_linear_regression.py
import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from linear_regression import MyOwnLinearRegression


def test_linear_regression_on_random_data():
    # Generate synthetic data: y = 3*x + 2 + noise
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    true_weight = 3.0
    true_bias = 2.0
    y = true_weight * X.flatten() + true_bias + np.random.randn(100) * 0.5

    model = MyOwnLinearRegression(learning_rate=0.01, n_iters=2000)
    model.fit(X, y)

    # After training, weight should be close to 3, bias close to 2
    assert abs(model.weights[0] - 3.0) < 0.3
    assert abs(model.bias - 2.0) < 0.3


def test_predict_returns_correct_shape():
    model = MyOwnLinearRegression()
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape
