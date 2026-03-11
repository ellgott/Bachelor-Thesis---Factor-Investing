import json

#file_path = 'f82rijiwafpanw3z.csv' 
#
#data = []
#
#with open(file_path, 'rb') as f:
#    for line in f:
#        data.append(line.decode('utf-8').strip().split(','))
#
#idx = data[0].index('gvkey')  
#headers = {header for header in data[0] if header != 'gvkey'} # Tar ut rubriker
#keys = {data[i][idx] for i in range(len(data)) if data[i][idx] != 'gvkey'} # Tar ut corp ID, unika värden
#
#
#data_dic = {
#    key: {
#        head: [
#            data[i+1][data[0].index(head)] if data[i+1][data[0].index(head)] != '' else 'NaN'
#            for i in range(len(data) - 1)
#            if data[i+1][idx] == key
#        ]
#        for head in headers
#    }
#    for key in keys
#}

#with open("compustat.js", "w", encoding="utf-8") as f:
#   json.dump(data_dic, f, ensure_ascii=False, indent=2)

file_path = 'crsp_2.csv' 

data = []

with open(file_path, 'rb') as f:
    for i, line in enumerate(f):
        if 0 < i < 24*10**5:
            continue
        else:
            data.append(line.decode('utf-8').strip().split(','))
            if i > 28*10**5:
                break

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


#'RETX', 'DLPRC', 'PRC', 'NCUSIP', 'SHRCD', 'RET', 'ASK', 'date', 'COMNAM', 'CUSIP', 'ASKHI', 'PERMCO', 'BID', 'DLPDT', 'SPREAD', 'SICCD', 'VOL', 'CFACSHR', 'TICKER', 'EXCHCD', 'DLSTCD', 'DLAMT', 'DLRET', 'CFACPR', 'NAICS'])

with open("CRSP_2_11.js", "w", encoding="utf-8") as f:
    json.dump(data_dic, f, ensure_ascii=False, indent=2)

#Finns ett korresponderande datum till varje värde då alla listor har samma length inom samma key
#Ligger under data_dic[id][datadate]