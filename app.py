from flask import Flask, render_template, request
import pickle
app = Flask(__name__)
@app.route('/')
def home():
    return "salary prediction API  running"

with open("model/sales_prediction_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    print(data)
    features = [data['TV'], data['Radio'], data['Newspaper']]
    prediction = model.predict([features])
    return {"prediction": prediction[0]}

if __name__ == '__main__':
    app.run(debug=True)
