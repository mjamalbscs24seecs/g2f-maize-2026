"""Colab: organisers' files -> tables of notebook 00 in FULL_ROOT. usage: python autoresearch/colab_prep.py FULL_ROOT"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILES = {'1_Training_Trait_Data_2014_2025.csv': ('1QLHq_lRCsUfMzUb-pjo8k5SBtj0wJzXo', 37267047),
         '2_Training_Meta_Data_2014_2025.csv': ('1iBBorbTeE-vjdXd7cI0sEUQDhIk1XuGA', 117546),
         '3_Training_Soil_Data_2015_2025.csv': ('1j5MWVLp3rXcebm7ToEgfpmKD_mCQOskJ', 33426),
         '4_Training_Weather_Data_2014_2025_full_year.csv': ('1x8IyrokkFeL4ll4J_tZnK9jdCA8M79QT', 12207591),
         '5_Genotype_Data_All_2014_2027_hybrids_2kSites_numeric.txt': ('16srdh_iKHCennfq3sLajn05JfTYbcHeE', 43390064),
         '6_Training_EC_Data_2014_2025.csv': ('1bVOmv_6ThbQ3h5MbvPaX8rIVxQXAW4Qk', 561853),
         '1_Submission_Template_2026.csv': ('1ROfpo3u4O6JYsGHO1SSxFrn5RooDx2YC', 247010),
         '2_Testing_Meta_Data_2026.csv': ('1SOlCceADc0her53MqAeumSvnwHLsXoBz', 9244),
         '3_Testing_Soil_Data_2026.csv': ('1MI1YI5JZq7U6xZ95dE3rZ92c8Nq8AOZh', 2906),
         '4_Testing_Weather_Data_2026_full_year.csv': ('1I2iJlBRM_eXcJQilbzi49yO2TMXTvWuB', 746831),
         '6_Testing_EC_Data_2026.csv': ('1eU3wMXkcjEX1cj3yVm240Ql4z3mwFQN-', 46478)}
FULL = Path(sys.argv[1])
RAW = FULL / 'raw'
RAW.mkdir(parents=True, exist_ok=True)


def get(item):
    name, (file_id, size) = item
    path = RAW / name
    for _ in range(3):
        if path.exists() and path.stat().st_size == size:
            return name, True
        subprocess.run(['gdown', '-q', file_id, '-O', str(path)], check=False)
    return name, path.exists() and path.stat().st_size == size


with ThreadPoolExecutor(4) as pool:
    bad = [name for name, ok in pool.map(get, FILES.items()) if not ok]
if bad:
    sys.exit(f'missing or other size: {bad}')
os.environ.update(MAIZE_BASE=str(FULL), MAIZE_DATA=str(RAW))
ns = {}
for i, cell in enumerate(json.load(open('notebooks/00_data_prep.ipynb', encoding='utf-8'))['cells'][:19]):
    if cell['cell_type'] == 'code':               # up to the save step: nothing is trained or scored
        exec(compile(''.join(cell['source']), f'cell{i}', 'exec'), ns)
print('PREP_OK')
