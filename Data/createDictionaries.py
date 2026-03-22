from merged_dic import mergeDatasets
from variabler import mergeWithVariables
from pathlib import Path

# Skapar dictionaries vid kommando av alla loggade CRSP.js-filer
# Vet inte riktigt än om den ska skicka ut en åt gången eller flera - återstår att se
# På formatet i MergedVariables/merged_dic_v1.js

def createDictionaries():
    dics = []
    for num in range(1,12):

        crsp_file = f'CRSP_{num}.js'

        dic = mergeDatasets(crsp_file)

        final_dic = mergeWithVariables(dic)
        dic.append(final_dic)
    
    return dics


