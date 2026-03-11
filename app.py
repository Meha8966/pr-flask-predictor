from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open('pr_model.pkl', 'rb'))
poly = pickle.load(open('poly_transform.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html', prediction_text='')

@app.route('/predict', methods=['POST'])
def predict():
    value = float(request.form['feature'])
    final_input = poly.transform([[value]])
    prediction = model.predict(final_input)[0]
    return render_template('index.html', prediction_text=round(prediction, 2))

if __name__ == "__main__":
    app.run(debug=True)