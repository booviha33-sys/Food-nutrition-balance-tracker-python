
import pandas as pd

# ==========================================
# 1. LOAD DATASETS
# ==========================================

data = pd.read_csv("results/food_clusters.csv")
food = pd.read_csv("dataset/food.csv")

print("Datasets loaded successfully!")

# ==========================================
# 2. PREPARE FOOD DESCRIPTIONS
# ==========================================

# Check whether description already exists
if "description" not in data.columns:

    # Handle duplicate column names from previous merges
    if "description_x" in data.columns:
        data["description"] = data["description_x"]

    elif "description_y" in data.columns:
        data["description"] = data["description_y"]

    else:
        # Merge descriptions from original food dataset
        food = food[["fdc_id", "description"]].drop_duplicates(
            subset="fdc_id"
        )

        data = data.merge(
            food,
            on="fdc_id",
            how="left"
        )

# ==========================================
# 3. CHECK REQUIRED COLUMNS
# ==========================================

features = [
    "calories",
    "protein",
    "carbohydrates",
    "fat",
    "fiber",
    "iron"
]

required_columns = ["cluster", "description"] + features

missing = [
    col for col in required_columns
    if col not in data.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# ==========================================
# 4. ANALYZE EACH CLUSTER
# ==========================================

for cluster in sorted(data["cluster"].unique()):

    group = data[data["cluster"] == cluster]

    print("\n" + "=" * 55)
    print(f"CLUSTER {cluster}")
    print("=" * 55)

    print("\nNumber of foods:", len(group))

    print("\nSample foods:")

    print(
        group["description"]
        .dropna()
        .head(15)
        .to_string(index=False)
    )

    print("\nAverage nutrition:")

    print(
        group[features]
        .mean()
        .round(2)
    )

# ==========================================
# 5. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("CLUSTER ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nTotal food records:", len(data))
print("\nFoods per cluster:")

print(data["cluster"].value_counts().sort_index())
