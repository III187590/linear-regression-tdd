# Linear Regression from Scratch (TDD + PyTest)

对应练习：`practice-pytest-TDD-2.md`

## 目录结构

```
linear_regression_tdd/
├── requirements.txt
├── linear_regression.py        # 从零实现的线性回归（批量梯度下降）
├── tests/
│   └── test_linear_regression.py
└── .github/workflows/test.yml
```

## 本地运行

```bash
pip install -r requirements.txt
pytest -v
```

预期：2 个测试全部 PASSED。

## 核心公式（梯度下降）

- 预测：`y_hat = X·w + b`
- 梯度：`dw = (2/n)·Xᵀ(y_hat − y)`，`db = (2/n)·Σ(y_hat − y)`
- 更新：`w ← w − lr·dw`，`b ← b − lr·db`

直接运行 `python linear_regression.py` 可看到在 `y = 3x + 2 + 噪声` 上
拟合出的权重 ≈ 3、偏置 ≈ 2 的演示。
