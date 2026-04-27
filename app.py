from flask import Flask, render_template, request

app = Flask(__name__)

# Same data (unchanged)
food_data = {
    "rice": {"calories": 130, "protein": 2.5, "iron": 0.2},
    "egg": {"calories": 155, "protein": 13, "iron": 1.2},
    "milk": {"calories": 42, "protein": 3.4, "iron": 0.03},
    "apple": {"calories": 52, "protein": 0.3, "iron": 0.1},
    "spinach": {"calories": 23, "protein": 2.9, "iron": 2.7}
}

recommended = {
    "calories": 2000,
    "protein": 50,
    "iron": 18
}

total = {"calories": 0, "protein": 0, "iron": 0}


@app.route("/", methods=["GET", "POST"])
def index():
    message = ""

    if request.method == "POST":
        food = request.form["food"].lower()
        qty = float(request.form["quantity"])

        if food in food_data:
            total["calories"] += (food_data[food]["calories"] * qty) / 100
            total["protein"] += (food_data[food]["protein"] * qty) / 100
            total["iron"] += (food_data[food]["iron"] * qty) / 100
            message = "Food added successfully!"
        else:
            message = "Food not found!"

    return render_template("index.html", total=total, message=message)


@app.route("/deficiency")
def deficiency():
    result = []

    for nutrient in total:
        if total[nutrient] < recommended[nutrient]:
            result.append(f"Low {nutrient}! Need more.")
        else:
            result.append(f"{nutrient} is sufficient.")

    return render_template("result.html", title="Deficiency Report", result=result)


@app.route("/suggestions")
def suggestions():
    result = []

    if total["protein"] < recommended["protein"]:
        result.append("Eat eggs, milk, or pulses for protein.")

    if total["iron"] < recommended["iron"]:
        result.append("Eat spinach, dates, or green vegetables for iron.")

    if total["calories"] < recommended["calories"]:
        result.append("Increase overall food intake.")

    return render_template("result.html", title="Suggestions", result=result)




@app.route("/score")
def score():
    scores = {}

    for nutrient in total:
        percent = (total[nutrient] / recommended[nutrient]) * 100
        scores[nutrient] = min(percent, 100)

    avg_score = sum(scores.values()) / len(scores)

    if avg_score >= 80:
        status = "Excellent 🟢"
    elif avg_score >= 50:
        status = "Moderate 🟡"
    else:
        status = "Poor 🔴"

    return render_template("score.html", scores=scores, avg=avg_score, status=status)

@app.route("/test")
def test():
    return "Working!"

if __name__ == "__main__":
    app.run(debug=True)