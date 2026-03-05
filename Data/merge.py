from pathlib import Path
import json


BASE_DIR = Path(__file__).resolve().parent.parent # Hämta data ur mappen Data/ och sätter home-directory till föregående mapp
json_crisp = BASE_DIR / "Data" / "CRSP.js"
json_compustat = BASE_DIR / "Data" / "compustat.js"

# Hämta dictionaries i json-filerna
with open(json_crisp, "r", encoding="utf-8") as f:
    crisp_dic = json.load(f)
with open(json_compustat, "r", encoding="utf-8") as f:
    compustat_dic = json.load(f)


for i, comp in enumerate(crisp_dic.keys()):
    company = crisp_dic[comp]
    print(company['CUSIP'])
    if i > 0:
        break
    
