from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app) # Permitir solicitudes CORS

# Cargar el modelo desde el archivo .pkl
modelo_path = os.path.join(os.path.dirname(__file__), 'modelo_prediccion_vistas_original.pkl')


with open(modelo_path, 'rb') as file:
    modelo = pickle.load(file)


@app.route('/')
def home():
    return "🎵 API para predicción de vistas en YouTube basada en audio-features de Spotify."

@app.route('/predecir', methods=['POST'])
def predecir():
    try:
        data = request.get_json(force=True, silent=False)
        print("📦 Datos recibidos:", data)

        # Extraer y convertir los 10 features
        entrada = np.array([[
            float(data["Danceability"]),
            float(data["Energy"]),
            float(data["Valence"]),
            float(data["Loudness"]),
            float(data["Speechiness"]),
            float(data["Acousticness"]),
            float(data["Instrumentalness"]),
            float(data["Tempo"]),
            float(data["Duration_ms"]),
            float(data["Stream"])
        ]])

        # Realizar predicción
        prediccion = modelo.predict(entrada)[0]

        return jsonify({
            "vistas": int(prediccion)
        })

    except Exception as e:
        print("❌ EXCEPCIÓN:", e)  # <-- Muestra el error real en consolaprint("❌ Error al procesar entrada:", str(e))
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)

