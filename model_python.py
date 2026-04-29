import os
import math
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from keras.utils import to_categorical
import pywt
import time

def calculate_entropy(text):
    frequencies = {}
    total_chars = 0
    for char in text:
        frequencies[char] = frequencies.get(char, 0) + 1
        total_chars += 1
    
    entropy = 0
    for count in frequencies.values():
        probability = count / total_chars
        entropy -= probability * math.log2(probability)
    
    return entropy

def extract_python_code(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        code = file.read()
    return code

def calculate_entropy_flow(code, chunk_size):
    entropy_flow = []
    for i in range(0, len(code), chunk_size):
        chunk = code[i:i+chunk_size]
        entropy = calculate_entropy(chunk)
        entropy_flow.append(entropy)
    return entropy_flow

def apply_wavelet_transform(entropy_flow, max_length):
    coeffs = pywt.wavedec(entropy_flow, 'db1', level=3)
    
    # 调整系数数组的大小，使它们具有相同的长度
    coeffs_adjusted = [np.pad(coeff, (0, max_length - len(coeff))) for coeff in coeffs]
    
    # 将调整后的系数数组连接起来
    coeffs_array = np.vstack(coeffs_adjusted)
    
    return coeffs_array

def get_data(directory, chunk_size):
    data = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.txt'):
                file_path = os.path.join(root, file)
                python_code = extract_python_code(file_path)
                if python_code:
                    entropy_flow = calculate_entropy_flow(python_code, chunk_size)
                    wavelet_coeffs = apply_wavelet_transform(entropy_flow, 23000)
                    data.append(wavelet_coeffs)
    return data

if __name__ == "__main__":
    directory_path = "E:/python_project/Dataset/工控场景恶意代码/ICS"
    chunk_size = 50
    
    # 获取数据
    start_time_1 = time.time()
    data = get_data(directory_path, chunk_size)
    
    # 将数据转换为 TensorFlow 张量并调整为 CNN 需要的格式
    X = np.array(data, dtype=object)
    X = np.expand_dims(X, axis=-1)  # 添加通道维度
    X = tf.convert_to_tensor(X, dtype=tf.float32)  # 将 NumPy 数组转换为 TensorFlow 张量
    y = np.load('E:/python_project/Entropy_information_detection/labels_ics.npy')
    
    # 将标签转换为分类格式
    y = to_categorical(y)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    end_time_1 = time.time()
    elapsed_time_1 = end_time_1 - start_time_1
    print(f"Total Execution Time: {elapsed_time_1} seconds")
    
    # 构建 CNN 模型
    model = Sequential()
    model.add(Conv1D(64, kernel_size=3, activation='relu', input_shape=(X.shape[1], 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(100, activation='relu'))
    model.add(Dense(y.shape[1], activation='softmax'))
    
    # 编译模型
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # 训练模型
    model.fit(X_train, y_train, epochs=10, verbose=1)
    
    # 测试模型
    start_time_2 = time.time()
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_test_classes = np.argmax(y_test, axis=1)
    
    accuracy = accuracy_score(y_test_classes, y_pred_classes)
    recall = recall_score(y_test_classes, y_pred_classes, average='macro')
    f1 = f1_score(y_test_classes, y_pred_classes, average='macro')

    print(f"Accuracy: {accuracy}, Recall: {recall}, F1 Score: {f1}")
    end_time_2 = time.time()
    elapsed_time_2 = end_time_2 - start_time_2
    print(f"Total Execution Time: {elapsed_time_2} seconds")