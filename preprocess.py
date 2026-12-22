
import pandas as pd
import os

# ==========================================
# 1. LOAD DATASETS
# ==========================================

food = pd.read_csv("dataset/food.csv")

food_nutrient = pd.read_csv(
    "dataset/food_nutrient.csv",
    low_memory=False
)

nutrient = pd.read_csv("dataset/nutrient.csv")

print("Datasets loaded successfully!")


# ==========================================
# 2. SELECT FOUNDATION FOODS
# ==========================================

foundation_food = food[
    food["data_type"] == "foundation_food"
].copy()

foundation_food = foundation_food.dropna(
    subset=["description"]
)

print("\nFoundation food records:", len(foundation_food))


# ==========================================
# 3. SELECT NUTRIENT FEATURES
# ==========================================

nutrient_ids = {
    2047: "calories",
    1003: "protein",
    1005: "carbohydrates",
    1004: "fat",
    1079: "fiber",
    1089: "iron"
}

selected_ids = list(nutrient_ids.keys())


# ==========================================
# 4. FILTER NUTRITION DATA
# ==========================================

selected_nutrients = food_nutrient[
    (food_nutrient["nutrient_id"].isin(selected_ids)) &
    (food_nutrient["fdc_id"].isin(foundation_food["fdc_id"]))
].copy()

selected_nutrients["amount"] = pd.to_numeric(
    selected_nutrients["amount"],
    errors="coerce"
)

selected_nutrients = selected_nutrients.dropna(
    subset=["amount"]
)


# ==========================================
# 5. PIVOT NUTRIENTS
# ==========================================

nutrition_wide = selected_nutrients.pivot_table(
    index="fdc_id",
    columns="nutrient_id",
    values="amount",
    aggfunc="mean"
).reset_index()

nutrition_wide = nutrition_wide.rename(
    columns=nutrient_ids
)


# ==========================================
# 6. MERGE FOOD DETAILS
# ==========================================

food_data = foundation_food[
    ["fdc_id", "description"]
].merge(
    nutrition_wide,
    on="fdc_id",
    how="inner"
)

features = list(nutrient_ids.values())

food_data = food_data.drop_duplicates(
    subset=["fdc_id"]
)


# ==========================================
# 7. CHECK NUTRIENT AVAILABILITY
# ==========================================

print("\n" + "=" * 55)
print("NUTRITION DATA AVAILABILITY")
print("=" * 55)

print("\nAvailable values:")
print(food_data[features].notna().sum())

print("\nMissing values:")
print(food_data[features].isnull().sum())

complete_data = food_data.dropna(
    subset=features
)

print("\nComplete records:", len(complete_data))


# ==========================================
# 8. SAVE DATASETS
# ==========================================

os.makedirs("processed", exist_ok=True)

food_data.to_csv(
    "processed/nutrition_merged.csv",
    index=False
)

complete_data.to_csv(
    "processed/nutrition_complete.csv",
    index=False
)

print("\n" + "=" * 55)
print("PREPROCESSING COMPLETED")
print("=" * 55)

print("Total foundation foods:", len(food_data))
print("Complete nutrition records:", len(complete_data))

print("\nSaved files:")
print("1. processed/nutrition_merged.csv")
print("2. processed/nutrition_complete.csv")
