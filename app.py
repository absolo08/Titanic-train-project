from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("best_model_T(2).pkl")   # replace with your Titanic model

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect data from form
        Pclass = int(request.form['Pclass'])
        Sex = int(request.form['Sex'])  # 0 = male, 1 = female
        Age = float(request.form['Age'])
        SibSp = int(request.form['SibSp'])
        Parch = int(request.form['Parch'])
        Fare = float(request.form['Fare'])
        Embarked = request.form['Embarked']  # 'C', 'Q', or 'S'

        # Convert Embarked into dummy variables
        Embarked_Q = 1 if Embarked == "Q" else 0
        Embarked_S = 1 if Embarked == "S" else 0
        # If both are 0 → Embarked = C (baseline)

        # Create DataFrame with consistent column names
        input_df = pd.DataFrame([{
            'Pclass': Pclass,
            'Sex': Sex,
            'Age': Age,
            'SibSp': SibSp,
            'Parch': Parch,
            'Fare': Fare,
            'Embarked_Q': Embarked_Q,
            'Embarked_S': Embarked_S
        }])

        # Make prediction
        prediction = model.predict(input_df)[0]

        # Send result to template
        result_text = "Survived ✅" if prediction == 1 else "Did not survive ❌"
        return render_template("index.html", prediction_text=result_text)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
