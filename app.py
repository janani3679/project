from flask import Flask, render_template, request
import pandas as pd

app = Flask(__name__)

df = pd.read_csv(
    "data/schemes - Sheet1 - schemes - Sheet1 - schemes - Sheet1 - schemes - Sheet1.csv"
)

# Same preprocessing as Streamlit
state_map = {
    "TN": "Tamil Nadu",
    "KA": "Karnataka",
    "KL": "Kerala",
    "AP": "Andhra Pradesh",
    "TS": "Telangana",
    "MH": "Maharashtra"
}

df["state"] = df["state"].replace(state_map)

df["education_level"] = df["education_level"].replace({
    "UG": "Undergraduate"
})

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():

    state = request.form["state"]
    gender = request.form["gender"]
    category = request.form["category"]
    education = request.form["education"]
    scheme_category = request.form["scheme_category"]
    occupation = request.form["occupation"]
    try:
        age = int(request.form["age"])
        income = int(request.form["income"])
    except:
        return "Invalid Age or Income"
  
    eligible = df.copy()

    eligible = eligible[
        (eligible["state"] == state) |
        (eligible["state"] == "India") |
        (eligible["state"] == "Any")
    ]

    eligible = eligible[
        (eligible["gender"] == gender) |
        (eligible["gender"] == "Any")
    ]

    eligible = eligible[
        (eligible["category"] == category) |
        (eligible["category"] == "Any")
    ]

    eligible = eligible[
        (eligible["education_level"] == education) |
        (eligible["education_level"] == "Any")
    ]

    eligible = eligible[
        (eligible["scheme_category"] == scheme_category) |
        (eligible["scheme_category"] == "Any")
    ]

    eligible = eligible[
        (eligible["occupation"] == occupation) |
        (eligible["occupation"] == "Any")
    ]

    eligible = eligible[
        eligible["min_age"] <= age
    ]

    eligible = eligible[
        eligible["max_income"] >= income
    ]

    eligible = eligible.drop_duplicates(subset=["scheme_name"])

    # Eligibility Score
    eligible["Eligibility Score"] = 0

    eligible.loc[
        eligible["state"] == state,
        "Eligibility Score"
    ] += 25

    eligible.loc[
        eligible["state"] == "India",
        "Eligibility Score"
    ] += 15

    eligible.loc[
        eligible["category"] == category,
        "Eligibility Score"
    ] += 25

    eligible.loc[
        eligible["category"] == "Any",
        "Eligibility Score"
    ] += 10

    eligible.loc[
        eligible["occupation"] == occupation,
        "Eligibility Score"
    ] += 25

    eligible.loc[
        eligible["occupation"] == "Any",
        "Eligibility Score"
    ] += 10

    eligible.loc[
        eligible["gender"] == gender,
        "Eligibility Score"
    ] += 10

    eligible.loc[
        eligible["gender"] == "Any",
        "Eligibility Score"
    ] += 5

    eligible["Eligibility Score"] += 25

    eligible.loc[
        eligible["state"] == "India",
        "Eligibility Score"
    ] -= 10
    eligible["Eligibility Score"] = eligible["Eligibility Score"].clip(upper=100)
    eligible = eligible.sort_values(
    by="Eligibility Score",
    ascending=False
)

    schemes = eligible.to_dict(orient="records")

    return render_template(
        "result.html",
        schemes=schemes,
        total_schemes=len(df),
        eligible_count=len(eligible)
    )


if __name__ == "__main__":
    app.run(debug=True)
    
