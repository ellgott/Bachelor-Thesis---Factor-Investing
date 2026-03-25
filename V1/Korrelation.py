import pandas as pd
import numpy as np
from Parametrar_enum import Alla_parametrar
from pathlib import Path
import json

# ----------------------------------------------------
# Hämtar alla parametrar från enum-klassen
# ----------------------------------------------------
features = [param.value for param in Alla_parametrar]

# ----------------------------------------------------
# Hämtar data 
# ----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "Data" / "merged_dic_v1.js"

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# ----------------------------------------------------
# Bygger en stor DataFrame fär alla företag
# ----------------------------------------------------
