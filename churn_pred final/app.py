import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template
import jinja2

# Create a FileSystemLoader to load templates from the 'templates' directory
loader = jinja2.FileSystemLoader('templates')

# Create a Jinja2 Environment using the loader
environment = jinja2.Environment(loader=loader)

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load("C:/Users/Swayam Muslonkar/Downloads/churn_pred final/churn_pred final/churn_model.pkl")
scaler = joblib.load("C:/Users/Swayam Muslonkar/Downloads/churn_pred final/churn_pred final/scaler_model.pkl")


@app.route('/')
def index():
    return render_template("index.html")  # Render the HTML form


@app.route('/predict', methods=['POST'])
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from the request
        data = request.get_json()

        # Convert to DataFrame
        input_data = pd.DataFrame([data])

        # Preprocess the input data (scaling numeric features)
        num_columns = [
            'AccountAge', 'MonthlyCharges', 'TotalCharges', 'ViewingHoursPerWeek',
            'AverageViewingDuration', 'ContentDownloadsPerMonth', 'UserRating',
            'SupportTicketsPerMonth', 'WatchlistSize', 'Charges_Hours_Interaction'
        ]

        # Scale numeric features
        input_data[num_columns] = scaler.transform(input_data[num_columns])

        # Predict churn probability
        prediction = model.predict(input_data)

        # Get churn probabilities (confidence)
        probabilities = model.predict_proba(input_data)

        # Extract the probability of the "Churn" class (assuming class 1 is "Churn")
        churn_probability = probabilities[0][1]

        # Create response dictionary
        response = {
            'Churn Prediction': int(prediction[0]),  # Churn or Not Churn
            'Confidence': round(churn_probability, 2)  # Confidence in the prediction, rounded to 2 decimal places
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True)
