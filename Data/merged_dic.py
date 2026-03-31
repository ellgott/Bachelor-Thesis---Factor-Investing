

import json
from pathlib import Path

from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

def mergeDatasets(CRSP_file):

    """
    Enkel merge: CRSP + Compustat med laggning av Compustat-datum 3 månader framåt.

    Logik:
    ------
    1. Lagga Compustat-datum 3 månader framåt
    2. För varje CRSP-rad: hitta bästa Compustat-match (backward)
    3. Spara resultat
    """

    BASE_DIR = Path(__file__).resolve().parent.parent

    with open(BASE_DIR / "Data" / "CRSP" / CRSP_file, "r", encoding="utf-8") as f:
        crsp_dic = json.load(f)

    with open(BASE_DIR / "Data" / "compustat.js", "r", encoding="utf-8") as f:
        comp_dic = json.load(f)

    # Lagga Compustat-datum 3 månader framåt
    for gvkey, comp_data in comp_dic.items():
        lagged_dates = []
        for orig_date_str in comp_data["datadate"]:
            dt = datetime.fromisoformat(orig_date_str)
            lagged_dt = dt + relativedelta(months=3)
            lagged_dt = lagged_dt.replace(day=1) + relativedelta(months=1) - timedelta(days=1)
            lagged_dates.append(lagged_dt.strftime("%Y-%m"))
        comp_data["datadate"] = lagged_dates

    # Mergear CRSP med Compustat
    merged_dic = {}  # Ny dictionary för merge-resultat

    for permno, crsp_data in crsp_dic.items():
        # Extrahera 8-siffrig CUSIP för matchning
        cusip_8 = crsp_data["CUSIP"][0][:8] if crsp_data["CUSIP"] and len(crsp_data["CUSIP"][0]) > 0 else None

        # Kopiera CRSP-data till en ny dictionary
        merged_row = {}
        for key, val in crsp_data.items():
            merged_row[key] = val if isinstance(val, list) else [val]
        if not cusip_8:
            merged_dic[permno] = merged_row
            continue


        # Backward match: För varje CRSP-datum, hitta bästa Compustat-match
        # för varje CRSP-datum, leta upp den största compustat-datum som är <= CRSP-datum  
        # om ingen finns, sätt None 
        # exempel: crsp-datum (månadtlig): 2020-04-30, 2020-05-31, 2020-06-30, 2020-07-31, 2020-08-31
        # compustat-datum (laggat kvartalsvis): 2020-03-31(Q1, laggat tillgänglig från 2020-06-30), 2020-06-30(Q2, laggat tillgänglig från 2020-09-30)


        for crsp_idx, crsp_date in enumerate(crsp_data["date"]):
            crsp_date = crsp_date[:7]
            best_match = None
            best_date = None
            for gvkey, comp_data in comp_dic.items():
                comp_cusip = comp_data["cusip"][0][:-1] if comp_data["cusip"] else None
                if comp_cusip != cusip_8:
                    continue
                for i, comp_date in enumerate(comp_data["datadate"]):
                    if comp_date <= crsp_date:
                        if best_date is None or comp_date > best_date:
                            best_date = comp_date
                            best_match = {}
                            for key, vals in comp_data.items():
                                if key not in ["cusip", "datadate"]:
                                    best_match[key] = vals[i] if i < len(vals) else None

            # Initiera Compustat-nycklar som tomma listor vid första iterationen
            if crsp_idx == 0:
                comp_keys = []
                if best_match:
                    comp_keys = [k for k in best_match.keys()]
                else:
                    for gvkey, comp_data in comp_dic.items():
                        comp_cusip = comp_data["cusip"][0][:-1] if comp_data["cusip"] else None
                        if comp_cusip == cusip_8 and comp_data["datadate"]:
                            comp_keys = [k for k in comp_data.keys() if k not in ["cusip", "datadate"]]
                            break
                for key in comp_keys:
                    merged_row[key] = []

            # Lägg till Compustat-värde eller None
            for key in merged_row.keys():
                if key not in ["CUSIP", "date"] and isinstance(merged_row[key], list):
                    if best_match and key in best_match:
                        merged_row[key].append(best_match[key])
                    else:
                        merged_row[key].append(None)
        merged_dic[permno] = merged_row

    #output_path = BASE_DIR / "Data" / "MergedData" / f"merged_dic_{num}.js"
    #with open(output_path, "w", encoding="utf-8") as f:
    #    json.dump(merged_dic, f, indent=2, default=str)

    # Test 
    #print(f"{len(merged_dic)} företag mergade")

    return merged_dic


if __name__ == "__main__":
    merged_dic = mergeDatasets("CRSP_1.js")
    print(merged_dic.keys())
    print(len(merged_dic))

