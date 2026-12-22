
import pandas as pd
import os

# ==========================================
# 1. DATASET FILE PATHS
# ==========================================

food_path = "dataset/food.csv"
food_nutrient_path = "dataset/food_nutrient.csv"
nutrient_path = "dataset/nutrient.csv"


# ==========================================
# 2. CHECK DATASET FILES
# ==========================================

files = [food_path, food_nutrient_path, nutrient_path]

for file in files:
    if not os.path.exists(file):
        raise FileNotFoundError(f"Dataset not found: {file}")


# ==========================================
# 3. LOAD DATASETS
# ==========================================

food = pd.read_csv(food_path)
food_nutrient = pd.read_csv(
    food_nutrient_path,
    low_memory=False
)
nutrient = pd.read_csv(nutrient_path)

print("\nAll datasets loaded successfully!")


# ==========================================
# 4. DATASET INSPECTION FUNCTION
# ==========================================

def inspect_data(name, data):

    print("\n" + "=" * 60)
    print(f"DATASET: {name}")
    print("=" * 60)

    print("\nShape (Rows, Columns):")
    print(data.shape)

    print("\nColumn Names:")
    print(data.columns.tolist())

    print("\nFirst 5 Records:")
    print(data.head().to_string(index=False))

    print("\nMissing Values:")
    print(data.isnull().sum().to_string())


# ==========================================
# 5. INSPECT ALL DATASETS
# ==========================================

inspect_data("FOOD", food)

inspect_data("FOOD NUTRIENT", food_nutrient)

inspect_data("NUTRIENT", nutrient)


# ==========================================
# 6. FOOD DATA TYPE ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("FOOD DATA TYPES")
print("=" * 60)

print(food["data_type"].value_counts().to_string())


# ==========================================
# 7. REQUIRED NUTRIENT IDENTIFICATION
# ==========================================

required_nutrients = [
    "Energy",
    "Protein",
    "Carbohydrate",
    "Total lipid",
    "Fiber",
    "Iron"
]

print("\n" + "=" * 60)
print("REQUIRED NUTRIENT DETAILS")
print("=" * 60)

for nutrient_name in required_nutrients:

    result = nutrient[
        nutrient["name"].str.contains(
            nutrient_name,
            case=False,
            na=False,
            regex=False
        )
    ]

    print(f"\n{nutrient_name}:")

    if not result.empty:

        print(
            result[["id", "name", "unit_name"]]
            .to_string(index=False)
        )

    else:
        print("No matching nutrient found.")


# ==========================================
# 8. DATASET SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print(f"Total Foods: {len(food)}")

print(f"Total Food Nutrient Records: {len(food_nutrient)}")

print(f"Total Nutrient Definitions: {len(nutrient)}")

print("\nDataset inspection completed successfully!")
