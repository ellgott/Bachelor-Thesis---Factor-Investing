import pandas as pd
from collections import Counter

def resolve_month_date(target_date, crisp_dic, prefer="most_common"):
    """
    Funktionen används ej just nu
    """
    target = pd.to_datetime(target_date)
    year = target.year
    month = target.month

    date_counter = Counter()

    for company in crisp_dic.values():
        company_dates = company.get("date", [])
        unique_dates_in_month = set()

        for d in company.get("date", []):
            try:
                dt = pd.to_datetime(d)
                if dt.year == year and dt.month == month:
                    unique_dates_in_month.add(dt)
            except Exception:
                pass
        
    for d in unique_dates_in_month:
        date_counter[d] += 1

    if not date_counter:
        raise ValueError(f"No data found for month {month} of year {year}.")

    if prefer == "first":
        return min(date_counter.keys())
    elif prefer == "last":
        return max(date_counter.keys())
    else:
        best_count = max(date_counter.values())
        candidates = [d for d, c in date_counter.items() if c == best_count]
        return max(candidates)