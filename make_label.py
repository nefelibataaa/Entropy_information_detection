import numpy as np

# 假设你有一个标签列表labels
labels = [0] * 2070 + [1] * 2070

# 将标签列表转换为NumPy数组
labels_array = np.array(labels)

# 保存为.npy文件
np.save('E:/python_project/Entropy_information_detection/labels_ics.npy', labels_array)