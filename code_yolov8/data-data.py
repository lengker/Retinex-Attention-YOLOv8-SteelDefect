import numpy as np
import matplotlib.pyplot as plt


# 方法一：简单线性计算
def method_one(data):
    """
    简单线性计算碳排放量，假设碳排放量与输入数据呈线性关系
    :param data: 输入数据，例如能源消耗等相关数据
    :return: 计算得到的碳排放量
    """
    # 假设碳排放量是输入数据乘以一个固定系数
    coefficient = 2.5
    return data * coefficient


# 方法二：考虑多种因素的复杂计算
def method_two(data):
    """
    考虑多种因素的复杂计算碳排放量，使用多项式计算
    :param data: 输入数据，例如能源消耗等相关数据
    :return: 计算得到的碳排放量
    """
    # 假设碳排放量由多项式计算得到
    return 1.2 * data ** 2 + 0.8 * data + 0.5


# 生成模拟数据
# 假设我们有一系列能源消耗数据作为输入
energy_consumptions = np.linspace(0, 10, 100)

# 使用两种方法计算碳排放量
emissions_method_one = method_one(energy_consumptions)
emissions_method_two = method_two(energy_consumptions)

# 计算两种方法结果的差异
differences = np.abs(emissions_method_one - emissions_method_two)

# 可视化结果
plt.figure(figsize=(12, 6))

# 绘制两种方法的碳排放量曲线
plt.subplot(1, 2, 1)
plt.plot(energy_consumptions, emissions_method_one, label='Method One')
plt.plot(energy_consumptions, emissions_method_two, label='Method Two')
plt.xlabel('Energy Consumption')
plt.ylabel('Carbon Emissions')
plt.title('Carbon Emissions Calculated by Two Methods')
plt.legend()

# 绘制两种方法结果的差异曲线
plt.subplot(1, 2, 2)
plt.plot(energy_consumptions, differences, color='red')
plt.xlabel('Energy Consumption')
plt.ylabel('Difference in Carbon Emissions')
plt.title('Difference between Two Calculation Methods')

plt.tight_layout()
plt.show()
