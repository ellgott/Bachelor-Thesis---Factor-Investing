from pathlib import Path
import json

# Hämta data ur mappen Data/ och sätter home-directory till föregående mapp

BASE_DIR = Path(__file__).resolve().parent.parent 
json_crisp = BASE_DIR / "Data" / "CRSP_1.js"
json_compustat = BASE_DIR / "Data" / "compustat.js"

# Hämta dictionaries i json-filerna
with open(json_crisp, "r", encoding="utf-8") as f:
    crsp_dic = json.load(f)
with open(json_compustat, "r", encoding="utf-8") as f:
    compustat_dic = json.load(f)
m = 0

# Nedan parar jag ihop värdena från compustat med crsp i en ny dictionary

for c in crsp_dic:
    crsp = crsp_dic[c]

    for g in compustat_dic:
        comp = compustat_dic[g]

        if crsp['CUSIP'][0] == comp['cusip'][0][:-1]:
            #print('match')
            new_keys = comp.keys()

            valid_indexes = []
            n = 0
            j = 'NaN'

            for i, d in enumerate(crsp['date']):

                n +=1

                if d in comp['datadate']:
                    j = comp['datadate'].index(d)
                    # Upprepa mätvärdena tre gånger
                    valid_indexes.append(j)
                    n = 0
                
                else:
                    if n<=2:
                        valid_indexes.append(j)

                    if n > 2:
                        valid_indexes.append('NaN')

            if m == 0:

                m+=1

            for nk in new_keys:
                crsp[nk] = [comp[nk][j] if j!='NaN' else 'NaN' for j in valid_indexes]

    crsp_dic[c] = crsp

combined_dictionary = crsp_dic

# Info: combined_dictionary innehåller PERMNO:s som "huvudnycklar"
# Med kommando combined_dictionary['företagsnummer'].keys() får ni ut alla parametrar som varje företag har information om
# OBS - det finns 'NaN's, det vill säga datapunkter som saknar registrerade värden
# Alla matchande index är från samma datum, det vill säga combined_dictionary['företagsnummer']['parameter_1][i] och combined_dictionary['företagsnummer']['parameter_2][i] är från samma datum

# Exempel:
# MÄTVÄRDEN SOM ÄR LOGGADE:
print(combined_dictionary["60628"].keys())

# Mätvärde oibdpq, datumet det är hämtat från
print(f'Mätpunkt: {combined_dictionary["60628"]['oibdpq'][3]}')
print(f'Datum för mätpunkt: {combined_dictionary["60628"]['date'][3]}')

# Printa 3 företag som exempel
for permno in list(combined_dictionary.keys())[:3]:
    print(f"\nFöretag {permno}:")
    data = combined_dictionary[permno]
    for key, vals in data.items():
        if isinstance(vals, list) and len(vals) > 5:
            print(f"  {key}: {vals[:5]}...")  # Första 5 värden
        else:
            print(f"  {key}: {vals}")




            
                
                    
                    



