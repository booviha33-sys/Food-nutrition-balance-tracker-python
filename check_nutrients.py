
import pandas as pd

food = pd.read_csv("dataset/food.csv")

food_nutrient = pd.read_csv(
    "dataset/food_nutrient.csv",
    low_memory=False
)

nutrient = pd.read_csv("dataset/nutrient.csv")

# Check energy nutrient definitions
print("\nENERGY NUTRIENT DEFINITIONS")

energy = nutrient[
    nutrient["name"].str.contains(
        "Energy",
        case=False,
        na=False
    )
]

print(
    energy[["id", "name", "unit_name"]]
    .to_string(index=False)
)

# Check availability of energy values
energy_ids = energy["id"].tolist()

energy_data = food_nutrient[
    food_nutrient["nutrient_id"].isin(energy_ids)
].copy()

print("\nENERGY RECORD COUNTS")

print(
    energy_data.groupby("nutrient_id")
    .agg(
        records=("fdc_id", "count"),
        unique_foods=("fdc_id", "nunique")
    )
)

# Check nutrient availability by food type
print("\nNUTRIENT AVAILABILITY BY FOOD TYPE")

selected_ids = [1008, 2047, 2048, 1003, 1005, 1004, 1079, 1089]

check = food_nutrient[
    food_nutrient["nutrient_id"].isin(selected_ids)
].merge(
    food[["fdc_id", "data_type"]],
    on="fdc_id",
    how="left"
)

print(
    check.groupby(["data_type", "nutrient_id"])
    ["amount"].count()
    .unstack(fill_value=0)
    .to_string()
)

print("\nDiagnostic completed!")
