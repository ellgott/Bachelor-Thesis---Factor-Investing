import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from Data.merged_dic import mergeDatasets
from Data.variabler import mergeWithVariables
from pathlib import Path
import json

# Skapar dictionaries vid kommando av alla loggade CRSP.js-filer
# Vet inte riktigt än om den ska skicka ut en åt gången eller flera - återstår att se
# På formatet i MergedVariables/merged_dic_v1.js

def createDictionaries():
    dics = []
    for num in range(1,5):

        crsp_file = f'CRSP_{num}.js'

        dic = mergeDatasets(crsp_file)

        final_dic = mergeWithVariables(dic)
        dics.append(final_dic)
    
    return dics
