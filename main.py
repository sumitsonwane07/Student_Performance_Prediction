from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load Model
model = joblib.load("student_marks_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        hours = float(request.form["hours"])

        new_data = pd.DataFrame({"Hours": [hours]})
        marks = model.predict(new_data)

        prediction = f"Predicted Marks: {marks[0]:.2f}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)