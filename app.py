import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Load the model once, from the same folder as this file
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knnregression.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default (ranges come from the training data)
FIELDS = [
    ("Square_Footage", "Square footage", 503, 4999, "1", 2500),
    ("Num_Bedrooms", "Bedrooms", 1, 5, "1", 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, "1", 2),
    ("Year_Built", "Year built", 1950, 2022, "1", 1990),
    ("Lot_Size", "Lot size (acres)", 0.52, 4.98, "0.01", 2.5),
    ("Garage_Size", "Garage (cars)", 0, 2, "1", 1),
    ("Neighborhood_Quality", "Neighbourhood quality (1 to 10)", 1, 10, "1", 6),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root { --teal:#0f4c5c; --mint:#e6f2ef; --sun:#ffb627; --ink:#14262c; --line:#b9d3cd; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--mint); color:var(--ink); font-family:Figtree,sans-serif; }
  main { max-width:960px; margin:40px auto; padding:0 16px; display:grid; grid-template-columns:1fr 1.4fr; }
  section { background:var(--teal); color:#fff; padding:36px 30px; border-radius:18px 0 0 18px; }
  h1 { font:800 2.3rem/1.1 "Bricolage Grotesque",sans-serif; margin:0 0 12px; }
  .price { margin-top:36px; border-top:4px solid var(--sun); padding-top:18px; }
  .price strong { display:block; font:800 2.8rem "Bricolage Grotesque",sans-serif; color:var(--sun); overflow-wrap:anywhere; }
  form { background:#fff; padding:36px 30px; border-radius:0 18px 18px 0; display:grid; grid-template-columns:1fr 1fr; gap:18px; align-content:start; }
  label { font-weight:600; font-size:.92rem; display:flex; flex-direction:column; justify-content:flex-end; gap:6px; }
  input { width:100%; padding:11px 12px; font:inherit; border:2px solid var(--line); border-radius:8px; }
  input:focus { outline:3px solid var(--sun); border-color:var(--teal); }
  button { grid-column:1/-1; padding:14px; font:600 1.05rem Figtree,sans-serif; background:var(--sun); color:var(--ink); border:0; border-radius:8px; cursor:pointer; }
  button:hover { background:#f2a50c; }
  button:focus-visible { outline:3px solid var(--teal); outline-offset:2px; }
  .error { grid-column:1/-1; color:#a4161a; margin:0; }
  @media (max-width:700px) {
    main { grid-template-columns:1fr; margin:16px auto; }
    section { border-radius:18px 18px 0 0; }
    form { border-radius:0 0 18px 18px; grid-template-columns:1fr; }
  }
</style>
</head>
<body>
<main>
  <section>
    <h1>What is this house worth?</h1>
    <p>Enter the details and get an estimate based on the 7 most similar homes in the training data.</p>
    <div class="price" aria-live="polite">
      {% if price %}Estimated price<strong>{{ price }}</strong>
      {% else %}Your estimate will appear here.{% endif %}
    </div>
  </section>
  <form method="post">
    {% if error %}<p class="error">{{ error }}</p>{% endif %}
    {% for name, label, low, high, step, default in fields %}
    <label>{{ label }}
      <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}"
             value="{{ values.get(name, default) }}" required>
    </label>
    {% endfor %}
    <button type="submit">Estimate price</button>
  </form>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    price, error = None, None
    if request.method == "POST":
        try:
            row = {}
            for name, label, low, high, *_ in FIELDS:
                value = float(request.form[name])
                if not low <= value <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                row[name] = value
            price = f"{model.predict(pd.DataFrame([row]))[0]:,.0f}"
        except KeyError:
            error = "Please fill in every field."
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, fields=FIELDS, values=request.form, price=price, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))