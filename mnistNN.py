import numpy as np
import matplotlib.pyplot as plt

data_file = open(r"C:\Users\user\OneDrive\문서\NN\mnist_dataset\mnist_train_100.csv", 'r')
data_list = data_file.readlines()
data_file.close()

all_values = data_list[0].split(',')
image_array = np.asarray(all_values[1:], dtype=float).reshape((28,28))
plt.imshow(image_array, cmap= 'Greys', interpolation='None')
scaled_input = (np.asarray(all_values[1:], dtype=float) / 255.0 * 0.99) + 0.01
onodes = 10
targets = np.zeros(onodes) + 0.01
targets[int(all_values[0])] = 0.99