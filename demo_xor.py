"""
============================================
  Demo: AI 学习 XOR 异或问题
  最简单的神经网络入门测试
============================================
"""
from neuralnet import NeuralNetwork
import numpy as np

# 数据：XOR 问题
# 输入: [0,0], [0,1], [1,0], [1,1]
# 输出: [0], [1], [1], [0]
x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_train = np.array([[0], [1], [1], [0]])

# 创建神经网络
ai = NeuralNetwork("XOR Learner")
ai.add_layer(2, 4, 'relu')     # 输入层 -> 隐藏层 (4神经元)
ai.add_layer(4, 4, 'relu')     # 隐藏层
ai.add_layer(4, 1, 'sigmoid')  # 隐藏层 -> 输出层
ai.set_loss('mse')

ai.summary()

print("🧠 开始训练...\n")
ai.train(x_train, y_train, epochs=2000, learning_rate=0.1, verbose=True)

print("\n🎯 测试结果:")
for x in x_train:
    pred = ai.predict(x)[0][0]
    expected = 1 if (x[0] != x[1]) else 0
    print(f"  输入: [{x[0]}, {x[1]}] → 预测: {pred:.4f} ({'✓' if abs(pred - expected) < 0.5 else '✗'})")

# 保存模型
ai.save("xor_model.json")
print("\n✅ XOR 学习完成！")
