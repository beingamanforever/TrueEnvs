#!/bin/sh
# Re-download the public-domain sources listed in data/MANIFEST.md into data/raw/.
set -e
cd "$(dirname "$0")/../data/raw" 2>/dev/null || { mkdir -p "$(dirname "$0")/../data/raw"; cd "$(dirname "$0")/../data/raw"; }
curl -sSfLO https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_csv_2024-10-31.zip
unzip -oq FoodData_Central_survey_food_csv_2024-10-31.zip -d fndds
for f in 2021/DataFiles/DR1IFF_L 2021/DataFiles/DR2IFF_L 2021/DataFiles/DEMO_L 2017/DataFiles/P_DR1IFF 2017/DataFiles/P_DR2IFF 2017/DataFiles/P_DEMO; do
  curl -sSfLO "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/$f.xpt"
done
shasum -a 256 *.zip *.xpt
curl -sSfLO https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip
unzip -oq FoodData_Central_sr_legacy_food_csv_2018-04.zip -d srlegacy
