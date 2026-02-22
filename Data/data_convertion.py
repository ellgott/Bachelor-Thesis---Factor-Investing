import numpy as np

file_path = 'f82rijiwafpanw3z.csv' 

data = []

with open(file_path, 'rb') as f:
    for line in f:
        data.append(line.decode('utf-8').strip().split(','))

print(len(data[0]), len(data[1]))

idx = data[0].index('gvkey')  
print(len(data))

data_dic = {key for key in data[i][idx] for i in len(data)}