import numpy as np
import pandas as pd
import time
from collections import deque

class RingBuffer:
    def __init__(self, size):
        self.size = size
        self.buffer = deque(maxlen=size)

    def push(self, value):
        self.buffer.append(value)

    def data(self):
        return np.array(self.buffer)

def generate_data(timestamp, nstock, num_nan):
    # 生成随机数据
    data = np.random.randn(timestamp, nstock)

    # 插入 NaN 值
    for _ in range(num_nan):
        row_idx = np.random.randint(0, timestamp)
        col_idx = np.random.randint(0, nstock)
        data[row_idx, col_idx] = np.nan

    return data

# 计算滚动均值
def rolling_mean(buffer_data):
    return np.nanmean(buffer_data, axis=0)

# 计算滚动标准差
def rolling_std(buffer_data):
    return np.nanstd(buffer_data, axis=0)

# 计算滚动偏度
def rolling_skew(buffer_data):
    mean = rolling_mean(buffer_data)
    std = rolling_std(buffer_data)
    skew = np.zeros(buffer_data.shape[1])

    for j in range(buffer_data.shape[1]):
        if std[j] > 0:  # 避免除以零
            skew[j] = np.nanmean(((buffer_data[:, j] - mean[j]) / std[j]) ** 3)
        else:
            skew[j] = np.nan  # 如果标准差为零，偏度定义为 NaN
    return skew
    # return mean/std

# 计算滚动峰度
def rolling_kurt(buffer_data):
    mean = rolling_mean(buffer_data)
    std = rolling_std(buffer_data)
    kurt = np.zeros(buffer_data.shape[1])
    for j in range(buffer_data.shape[1]):
        if std[j] > 0:  # 避免除以零
            kurt[j] = np.nanmean(((buffer_data[:, j] - mean[j]) / std[j]) ** 4) - 3
        else:
            kurt[j] = np.nan  # 如果标准差为零，峰度定义为 NaN
    return kurt

def main():
    timestamp = 100000
    nstock = 40
    windows = 30
    num_nan = 10000

    # 记录开始时间
    start_time = time.time()

    # 生成数据
    data = generate_data(timestamp, nstock, num_nan)

    # 创建 RingBuffer
    buffer = RingBuffer(windows)

    for i in range(data.shape[0]):
        buffer.push(data[i, :])

        if i >= windows - 1:
            buffer_data = buffer.data()
            mean_result = rolling_mean(buffer_data)
            # std_result = rolling_std(buffer_data)
            # skew_result = rolling_skew(buffer_data)  # 添加偏度计算
            # kurt_result = rolling_kurt(buffer_data)  # 添加峰度计算
    # 记录结束时间
    end_time = time.time()

    # 打印整个测试的耗时
    print(f"Total time taken: {end_time - start_time} seconds")

if __name__ == "__main__":
    main()