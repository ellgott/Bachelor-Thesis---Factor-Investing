import json

file_path = 'f82rijiwafpanw3z.csv' 

data = []

with open(file_path, 'rb') as f:
    for line in f:
        data.append(line.decode('utf-8').strip().split(','))

idx = data[0].index('gvkey')  
headers = {header for header in data[0] if header != 'gvkey'} # Tar ut rubriker
keys = {data[i][idx] for i in range(len(data)) if data[i][idx] != 'gvkey'} # Tar ut corp ID, unika värden


data_dic = {
    key: {
        head: [
            data[i+1][data[0].index(head)] if data[i+1][data[0].index(head)] != '' else 'NaN'
            for i in range(len(data) - 1)
            if data[i+1][idx] == key
        ]
        for head in headers
    }
    for key in keys
}

with open("compustat.js", "w", encoding="utf-8") as f:
   json.dump(data_dic, f, ensure_ascii=False, indent=2)

file_path = 'izqa0jrm6f5k4clx.csv' 

data = []

with open(file_path, 'rb') as f:
    for line in f:
        data.append(line.decode('utf-8').strip().split(','))

idx = data[0].index('PERMNO')
keys = {data[i][idx] for i in range(len(data)) if data[i][idx] != 'PERMNO'}

headers = {header for header in data[0] if header != 'PERMNO'}


data_dic = {
    key: {
        head: [
            data[i+1][data[0].index(head)] if data[i+1][data[0].index(head)] != '' else 'NaN'
            for i in range(len(data) - 1)
            if data[i+1][idx] == key
        ]
        for head in headers
    }
    for key in keys
}




with open("CRSP.js", "w", encoding="utf-8") as f:
    json.dump(data_dic, f, ensure_ascii=False, indent=2)

#Finns ett korresponderande datum till varje värde då alla listor har samma length inom samma key
#Ligger under data_dic[id][datadate]