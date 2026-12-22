
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# 1. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__, template_folder=".")

# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "results", "food_clusters.csv")
FOOD_PATH = os.path.join(BASE_DIR, "dataset", "food.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "food_cluster_model.pkl")

FEATURES = [
    "calories",
    "protein",
    "carbohydrates",
    "fat",
    "fiber",
    "iron"
]

# ==========================================
# 3. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

food_data = pd.read_csv(DATA_PATH)

# Load descriptions if missing
if "description" not in food_data.columns:

    if not os.path.exists(FOOD_PATH):
        raise FileNotFoundError(f"Food dataset not found: {FOOD_PATH}")

    original_foods = pd.read_csv(FOOD_PATH)

    descriptions = original_foods[
        ["fdc_id", "description"]
    ].drop_duplicates(subset="fdc_id")

    food_data = food_data.merge(
        descriptions,
        on="fdc_id",
        how="left"
    )

# Validate required columns
required_columns = ["fdc_id", "description"] + FEATURES

missing_columns = [
    col for col in required_columns
    if col not in food_data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

# Clean dataset
food_data["description"] = food_data["description"].astype(str)

for nutrient in FEATURES:
    food_data[nutrient] = pd.to_numeric(
        food_data[nutrient],
        errors="coerce"
    )

food_data = food_data.dropna(
    subset=["description"] + FEATURES
).copy()

food_data = food_data[
    np.isfinite(food_data[FEATURES]).all(axis=1)
].copy()

food_data = food_data.reset_index(drop=True)

print("USDA dataset loaded successfully!")
print("Available foods:", len(food_data))

# ==========================================
# 4. LOAD TRAINED ML MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained ML model not found. Run train_model.py first."
    )

saved_model = joblib.load(MODEL_PATH)

kmeans = saved_model["model"]
scaler = saved_model["scaler"]

print("K-Means model loaded successfully!")
print("Number of clusters:", kmeans.n_clusters)

# ==========================================
# 5. NUTRITION TARGETS
# ==========================================

# General illustrative daily targets.
# Actual requirements vary between individuals.

recommended = {
    "calories": 2000,
    "protein": 50,
    "carbohydrates": 275,
    "fat": 78,
    "fiber": 28,
    "iron": 18
}

# ==========================================
# 6. DAILY NUTRITION TOTALS
# ==========================================

total = {
    nutrient: 0.0
    for nutrient in FEATURES
}

daily_foods = []

# ==========================================
# 7. CLUSTER INTERPRETATION
# ==========================================

cluster_names = {
    0: "Low-calorie food group",
    1: "Carbohydrate-rich food group",
    2: "Fat-rich food group",
    3: "Fiber-rich food group"
}


def get_cluster_name(cluster):

    return cluster_names.get(
        int(cluster),
        f"Nutrition group {cluster}"
    )


# ==========================================
# 8. FOOD SEARCH
# ==========================================

def search_food(name):

    name = name.strip().casefold()

    if not name:
        return None

    matches = food_data[
        food_data["description"].str.casefold() == name
    ]

    if matches.empty:

        matches = food_data[
            food_data["description"].str.contains(
                name,
                case=False,
                na=False,
                regex=False
            )
        ]

    if matches.empty:
        return None

    return matches.iloc[0]


# ==========================================
# 9. FOOD AUTOCOMPLETE API
# ==========================================

@app.route("/search-foods")
def search_foods():

    query = request.args.get("q", "").strip()

    if len(query) < 2:
        return jsonify([])

    matches = food_data[
        food_data["description"].str.contains(
            query,
            case=False,
            na=False,
            regex=False
        )
    ]

    suggestions = (
        matches["description"]
        .drop_duplicates()
        .head(10)
        .tolist()
    )

    return jsonify(suggestions)


# ==========================================
# 10. ML PREDICTION
# ==========================================

def predict_food_cluster(food):

    values = pd.DataFrame(
        [[food[nutrient] for nutrient in FEATURES]],
        columns=FEATURES
    )

    scaled_values = scaler.transform(values)

    prediction = kmeans.predict(scaled_values)

    cluster = int(prediction[0])

    return cluster, get_cluster_name(cluster)


# ==========================================
# 11. HOME PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def index():

    message = ""
    selected_food = None

    if request.method == "POST":

        food_name = request.form.get("food", "").strip()

        try:

            quantity = float(
                request.form.get("quantity", 0)
            )

            if not np.isfinite(quantity) or quantity <= 0:

                message = "Please enter a valid quantity."

            elif not food_name:

                message = "Please enter a food name."

            else:

                food = search_food(food_name)

                if food is None:

                    message = "Food not found in USDA dataset."

                else:

                    cluster, cluster_name = predict_food_cluster(food)

                    nutrition = {}

                    for nutrient in FEATURES:

                        amount = (
                            float(food[nutrient])
                            * quantity / 100
                        )

                        total[nutrient] += amount

                        nutrition[nutrient] = round(
                            amount, 2
                        )

                    selected_food = {
                        "name": food["description"],
                        "quantity": quantity,
                        "nutrition": nutrition,
                        "cluster": cluster,
                        "cluster_name": cluster_name
                    }

                    daily_foods.append(selected_food)

                    message = (
                        f"{food['description']} added successfully!"
                    )

        except (ValueError, TypeError):

            message = "Please enter a valid numeric quantity."

    return render_template(
        "index.html",
        total=total,
        message=message,
        recommended=recommended,
        daily_foods=daily_foods,
        selected_food=selected_food
    )


# ==========================================
# 12. DEFICIENCY REPORT
# ==========================================

@app.route("/deficiency")
def deficiency():

    result = []

    for nutrient in FEATURES:

        current = total[nutrient]
        target = recommended[nutrient]

        if current < target:

            result.append(
                f"Low {nutrient}! "
                f"Consumed {current:.2f} / {target}."
            )

        else:

            result.append(
                f"{nutrient.capitalize()} target reached."
            )

    return render_template(
        "result.html",
        title="Nutrition Report",
        result=result
    )


# ==========================================
# 13. FOOD SUGGESTIONS
# ==========================================

@app.route("/suggestions")
def suggestions():

    result = []

    if total["protein"] < recommended["protein"]:

        result.append(
            "Consider protein-rich foods such as eggs, "
            "milk, pulses and legumes."
        )

    if total["iron"] < recommended["iron"]:

        result.append(
            "Consider iron-rich foods such as spinach, "
            "lentils and seeds."
        )

    if total["fiber"] < recommended["fiber"]:

        result.append(
            "Consider fiber-rich foods such as vegetables, "
            "fruits, flaxseed and whole grains."
        )

    if total["carbohydrates"] < recommended["carbohydrates"]:

        result.append(
            "Consider balanced carbohydrate sources "
            "such as whole grains and fruits."
        )

    if total["fat"] < recommended["fat"]:

        result.append(
            "Include appropriate sources of healthy fats "
            "such as nuts and seeds."
        )

    if total["calories"] < recommended["calories"]:

        result.append(
            "Your recorded calorie intake is below the "
            "illustrative daily target."
        )

    if not result:

        result.append(
            "All tracked nutrients have reached their "
            "illustrative daily targets."
        )

    return render_template(
        "result.html",
        title="Food Suggestions",
        result=result
    )


# ==========================================
# 14. NUTRITION SCORE
# ==========================================

@app.route("/score")
def score():

    scores = {}

    for nutrient in FEATURES:

        percent = (
            total[nutrient] /
            recommended[nutrient]
        ) * 100

        scores[nutrient] = min(percent, 100)

    avg_score = sum(scores.values()) / len(scores)

    if avg_score >= 80:

        status = "Excellent"

    elif avg_score >= 50:

        status = "Moderate"

    else:

        status = "Needs Improvement"

    return render_template(
        "score.html",
        scores=scores,
        avg=avg_score,
        status=status
    )


# ==========================================
# 15. ML FOOD CLASSIFICATION
# ==========================================

@app.route("/classification")
def classification():

    classified_foods = food_data.copy()

    X = classified_foods[FEATURES]

    X_scaled = scaler.transform(X)

    predictions = kmeans.predict(X_scaled)

    classified_foods["cluster"] = predictions

    clusters = {}

    for cluster_number in sorted(
        classified_foods["cluster"].unique()
    ):

        cluster_foods = classified_foods[
            classified_foods["cluster"] == cluster_number
        ].copy()

        clusters[int(cluster_number)] = {
            "name": get_cluster_name(cluster_number),
            "count": len(cluster_foods),
            "foods": cluster_foods.to_dict(orient="records")
        }

    return render_template(
        "classification.html",
        clusters=clusters,
        total_foods=len(classified_foods)
    )


# ==========================================
# 16. RESET DAILY TRACKING
# ==========================================

@app.route("/reset")
def reset():

    for nutrient in FEATURES:
        total[nutrient] = 0.0

    daily_foods.clear()

    return render_template(
        "index.html",
        total=total,
        message="Daily nutrition tracking reset successfully!",
        recommended=recommended,
        daily_foods=daily_foods,
        selected_food=None
    )


# ==========================================
# 17. TEST ROUTE
# ==========================================

@app.route("/test")
def test():

    return {
        "status": "Working",
        "dataset_foods": len(food_data),
        "ml_model": "K-Means",
        "clusters": int(kmeans.n_clusters)
    }


# ==========================================
# 18. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)
