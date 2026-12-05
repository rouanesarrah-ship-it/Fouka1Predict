from flask import Flask, render_template_string, request
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# --- 1. Données Synthétiques Fouka 1 (200 observations) ---
np.random.seed(42)
n = 200
temp = np.random.uniform(15, 30, n)
debit = np.random.uniform(40000, 55000, n)
tds = np.random.uniform(35000, 39000, n)
# Pression augmente avec TDS et Température = Colmatage
pression = 55 + 0.4*(temp-20) + 0.0002*(tds-35000) + np.random.normal(0, 2, n)
df = pd.DataFrame({'Temperature': temp, 'Debit': debit, 'TDS': tds, 'Pression': pression})

X = df[['Temperature','Debit','TDS']]
y = df['Pression']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred_test = model.predict(X_test)
r2 = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
corr = df.corr()['Pression'].to_dict()

def get_status(p):
    if p < 65: return "LOW - Membrane Propre 🟢", "green"
    elif p < 72: return "MEDIUM - Colmatage Modéré 🟡", "orange"
    else: return "HIGH - Colmatage Élevé 🔴 - Lavage Recommandé", "red"

@app.route('/', methods=['GET','POST'])
def home():
    temp_v = float(request.form.get('temp', 22.5)) if request.method=='POST' else 22.5
    debit_v = float(request.form.get('debit', 50400)) if request.method=='POST' else 50400
    tds_v = float(request.form.get('tds', 37000)) if request.method=='POST' else 37000
    pred = model.predict([[temp_v, debit_v, tds_v]])[0]
    status, color = get_status(pred)
    colmatage = max(0, (pred-55)/25*100)
    alert = "⚠️ ALERTE: Lavage chimique nécessaire!" if pred >= 72 else "✅ Fonctionnement normal" if pred < 65 else "⚠️ Surveillance renforcée"

    html = f"""
    <html><head><title>SDEM FOUKA 1 - IA Prediction</title>
    <style>body{{font-family:Arial;text-align:center;background:#eef2f7;padding:20px}}
    .card{{background:white;padding:20px;border-radius:15px;max-width:600px;margin:auto;box-shadow:0 4px 15px rgba(0,0,0,0.1)}}
    input{{padding:10px;width:80%;margin:5px;border-radius:8px;border:1px solid #ccc}}
    button{{padding:12px 25px;background:#007bff;color:white;border:none;border-radius:8px;font-size:16px;cursor:pointer}}
    .metric{{display:inline-block;background:#f8f9fa;padding:10px 15px;margin:5px;border-radius:10px}}
    </style></head><body>
    <div class="card">
    <h1>🌊 SDEM FOUKA 1 - DESSALEMENT</h1>
    <h3>Application des Méthodes d'IA pour la Prédiction du Colmatage</h3>
    <div><div class="metric"><b>R² = {r2:.3f}</b><br>Précision</div>
    <div class="metric"><b>MAE = {mae:.2f} bar</b><br>Erreur Moyenne</div>
    <div class="metric"><b>200</b><br>Observations</div></div>
    <form method="POST">
    Température (°C)<br><input name="temp" value="{temp_v}"><br>
    Débit (m³/j)<br><input name="debit" value="{debit_v}"><br>
    TDS (mg/L)<br><input name="tds" value="{tds_v}"><br><br>
    <button>PRÉDIRE 🔮</button></form>
    <h2 style="color:{color}">{pred:.1f} bar</h2>
    <h3 style="color:{color}">{status}</h3>
    <p><b>Colmatage Estimé:</b> {colmatage:.1f}%</p>
    <p><b>{alert}</b></p>
    <hr><h3>📊 Corrélation avec la Pression</h3>
    <p>Température: {corr['Temperature']:.2f} | Débit: {corr['Debit']:.2f} | TDS: {corr['TDS']:.2f}</p>
    <p style="font-size:12px;color:gray">Modèle: Linear Regression | PFE - Fouka 1</p>
    </div></body></html>
    """
    return render_template_string(html)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
