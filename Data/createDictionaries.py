import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from Data.merged_dic import mergeDatasets
from Data.variabler import mergeWithVariables
from pathlib import Path
import json
from collections import defaultdict


# Skapar dictionaries vid kommando av alla loggade CRSP.js-filer
# Vet inte riktigt än om den ska skicka ut en åt gången eller flera - återstår att se
# På formatet i MergedVariables/merged_dic_v1.js

def createDictionaries():
    dic_list = []
    for num in range(1,3):

        crsp_file = f'CRSP_{num}.js'

        dic = mergeDatasets(crsp_file)

        final_dic = mergeWithVariables(dic)
        dic_list.append(final_dic)

    total_dictionary = defaultdict(lambda: defaultdict(list))

    for dic in dic_list:
        for company, props in dic.items():
            for key, value in props.items():
                total_dictionary[company][key].extend(value)

    total_dictionary = {c: dict(props) for c, props in total_dictionary.items()}

    return total_dictionary, dic_list

total, dic_list = createDictionaries()

with open(f"test_total.js", "w", encoding="utf-8") as f:
    json.dump(total, f, ensure_ascii=False, indent=2)