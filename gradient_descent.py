# gradient_descent.py
# Date: 2026-04-06
# Version: v1.0
# Description: 多变量线性回归 + 梯度下降 + Feature Scaling
# Author: 里阿宝

import numpy as np
import matplotlib.pyplot as plt

# ==================== 1. 生成模拟数据（石膏板缺陷率预测） ====================
np.random.seed(42)
m = 200  # 样本数量

# 3个特征：温度、湿度、生产线速度
X = np.random.rand(m, 3) * 100
true_w = np.array([0.5, 0.3, -0.2])
true_b = 10
y = X @ true_w + true_b + np.random.randn(m) * 8  # 添加噪声


# ==================== 2. Feature Scaling（非常重要！） ====================
def feature_scaling(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    X_scaled = (X - mean) / std
    return X_scaled, mean, std


X_scaled, X_mean, X_std = feature_scaling(X)

# 添加偏置项 (intercept)
X_b = np.c_[np.ones((m, 1)), X_scaled]  # shape: (200, 4)


# ==================== 3. 梯度下降函数 ====================
def gradient_descent(X, y, learning_rate=0.1, num_iterations=1000):
    m = len(y)
    w = np.zeros(X.shape[1])  # 初始化参数
    cost_history = []

    for i in range(num_iterations):
        predictions = X @ w
        errors = predictions - y
        gradients = (1 / m) * (X.T @ errors)
        w = w - learning_rate * gradients

        cost = (1 / (2 * m)) * np.sum(errors ** 2)
        cost_history.append(cost)

        if i % 100 == 0:
            print(f"Iteration {i:4d} | Cost = {cost:.6f}")

    return w, cost_history


# ==================== 4. 运行实验 ====================
print("=== 开始训练 (Learning Rate = 0.1) ===")
w_final, cost_history = gradient_descent(X_b, y, learning_rate=0.01, num_iterations=800)

print("\n训练完成！最终参数:", w_final)

# ==================== 5. 画 Cost 曲线 ====================
plt.figure(figsize=(10, 6))
plt.plot(cost_history)
plt.xlabel('Number of Iterations')
plt.ylabel('Cost (J)')
plt.title('Gradient Descent with Feature Scaling (Learning Rate = 0.1)')
plt.grid(True)
plt.show()

# ==================== 6. 对比不同 Learning Rate ====================
learning_rates = [0.001, 0.01, 0.1, 0.5]
plt.figure(figsize=(12, 7))

for lr in learning_rates:
    print(f"\n=== 测试 Learning Rate = {lr} ===")
    _, cost_hist = gradient_descent(X_b, y, learning_rate=lr, num_iterations=600)
    plt.plot(cost_hist, label=f'α = {lr}')

plt.xlabel('Iterations')
plt.ylabel('Cost')
plt.title('Effect of Different Learning Rates (with Feature Scaling)')
plt.legend()
plt.grid(True)
plt.show()