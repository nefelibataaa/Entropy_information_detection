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

def extract_js_code(file_path):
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
    coeffs = pywt.wavedec(entropy_flow, 'db1', level=2)
    
    # 调整系数数组的大小，使它们具有相同的长度
    coeffs_adjusted = [np.pad(coeff, (0, max_length - len(coeff))) for coeff in coeffs]
    
    # 将调整后的系数数组连接起来
    coeffs_array = np.hstack(coeffs_adjusted)
    
    return coeffs_array

def get_data(directory, chunk_size):
    data = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.js'):
                file_path = os.path.join(root, file)
                js_code = extract_js_code(file_path)
                if js_code:
                    entropy_flow = calculate_entropy_flow(js_code, chunk_size)
                    wavelet_coeffs = apply_wavelet_transform(entropy_flow, 5000)
                    data.append(wavelet_coeffs)
    return data

if __name__ == "__main__":
    directory_path = "E:/python_project/Dataset/JavaScript源代码/js"
    chunk_size = 50
    
    # 获取数据
    start_time_1 = time.time()
    data = get_data(directory_path, chunk_size)
    y = np.load('E:/python_project/Entropy_information_detection/labels_js.npy')
    y = np.array(y, dtype=np.int32)
    X = np.array(data, dtype=np.float32)
  
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train = np.expand_dims(X_train, axis=-1)  # 添加通道维度
    X_test = np.expand_dims(X_test, axis=-1)    # 添加通道维度
    X_train = tf.convert_to_tensor(X_train, dtype=tf.float32)  # 将 NumPy 数组转换为 TensorFlow 张量
    X_test = tf.convert_to_tensor(X_test, dtype=tf.float32)    # 将 NumPy 数组转换为 TensorFlow 张量
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)
    end_time_1 = time.time()
    elapsed_time_1 = end_time_1 - start_time_1
    print(f"Total Execution Time: {elapsed_time_1} seconds")

    # 构建 CNN 模型
    model = Sequential()
    model.add(Conv1D(64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(100, activation='relu'))
    model.add(Dense(y_train.shape[1], activation='softmax'))
    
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