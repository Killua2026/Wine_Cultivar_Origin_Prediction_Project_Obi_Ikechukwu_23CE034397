import numpy as np
from flask import Flask, request, render_template
import joblib
import os

app = Flask(__name__)

# Load Model
base_dir = os.path.abspath(os.path.dirname(__file__))
model_path = os.path.join(base_dir, 'model', 'wine_cultivar_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data in exact order: alcohol, malic_acid, magnesium, flavanoids, color_intensity, proline
        features = [
            float(request.form['alcohol']),
            float(request.form['malic_acid']),
            float(request.form['magnesium']),
            float(request.form['flavanoids']),
            float(request.form['color_intensity']),
            float(request.form['proline'])
        ]

        final_features = [np.array(features)]
        prediction = model.predict(final_features)
        
        # Map 0,1,2 to Class Names
        cultivar_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
        result = cultivar_map.get(prediction[0], "Unknown")
        
        return render_template('index.html', prediction_text=f"Predicted Origin: {result}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)