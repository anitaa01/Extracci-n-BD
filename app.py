from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# --- Cargar modelo y escalador ---
modelo = joblib.load("diabetes_model.pkl")
scaler = joblib.load("diabetes_scaler.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Obtener valores del formulario
        Pregnancies = float(request.form['Pregnancies'])
        Glucose = float(request.form['Glucose'])
        BloodPressure = float(request.form['BloodPressure'])
        SkinThickness = float(request.form['SkinThickness'])
        Insulin = float(request.form['Insulin'])
        BMI = float(request.form['BMI'])
        DiabetesPedigreeFunction = float(request.form['DiabetesPedigreeFunction'])
        Age = float(request.form['Age'])

        entrada = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                             Insulin, BMI, DiabetesPedigreeFunction, Age]])

        entrada_escalada = scaler.transform(entrada)
        prediccion = modelo.predict(entrada_escalada)[0]
        prob = modelo.predict_proba(entrada_escalada)[0][1]

        if prediccion == 1:
            resultado = f"Riesgo de diabetes detectado (Probabilidad: {prob*100:.2f}%)"
            color = "danger"
        else:
            resultado = f"Sin riesgo de diabetes (Probabilidad: {prob*100:.2f}%)"
            color = "success"

        return render_template('index.html', resultado=resultado, color=color)

    except Exception as e:
        return render_template('index.html', resultado=f"Error: {str(e)}", color="warning")

if __name__ == '__main__':
    app.run(debug=True)
