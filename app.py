from flask import Flask, render_template_string, request
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# --- Données Fouka 1 - 200 observations - TOUS LES PARAMÈTRES ---
np.random.seed(42)
n = 200
data = {
    'Temperature': np.random.uniform(15, 30, n),
    'Debit': np.random.uniform(40000, 55000, n),
    'TDS': np.random.uniform(35000, 39000, n),
    'pH': np.random.uniform(7.5, 8.4, n),
    'Turbidite': np.random.uniform(0.1, 1.5, n),
    'Conductivite': np.random.uniform(52000, 58000, n),
    'SDI': np.random.uniform(2.0, 4.5, n),
    'Chlore': np.random.uniform(0.1, 0.5, n),
    'Pression_Entree': np.random.uniform(55, 65, n),
    'Pression_Sortie': np.random.uniform(50, 60, n),
    'Recovery': np.random.uniform(40, 48, n),
}
# Pression = Colmatage dépend de tout
data['Pression'] = 55 + 0.4*(data['Temperature']-20) + 0.0002*(data['TDS']-35000) + 2*data['SDI'] + 1.5*data['Turbidite'] + np.random.normal(0, 2, n)
df = pd.DataFrame(data)

features = ['Temperature','Debit','TDS','pH','Turbidite','Conductivite','SDI','Chlore','Pression_Entree','Pression_Sortie','Recovery']
X = df[features]
y = df['Pression']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
r2 = r2_score(y_test, model.predict(X_test))
mae = mean_absolute_error(y_test, model.predict(X_test))
corr = df.corr()['Pression'].to_dict()

def get_status(p):
    if p < 65: return "LOW - Membrane Propre 🟢", "green"
    elif p < 72: return "MEDIUM - Colmatage Modéré 🟡", "orange"
    else: return "HIGH - Colmatage Élevé 🔴 - Lavage Recommandé", "red"

@app.route('/', methods=['GET','POST'])
def home():
    vals = {}
    defaults = {'Temperature':22.5,'Debit':50400,'TDS':37000,'pH':8.0,'Turbidite':0.5,'Conductivite':55000,'SDI':3.0,'Chlore':0.2,'Pression_Entree':60,'Pression_Sortie':55,'Recovery':45}
    for k in features:
        vals[k] = float(request.form.get(k, defaults[k])) if request.method=='POST' else defaults[k]
    pred = model.predict([[vals[k] for k in features]])[0]
    status, color = get_status(pred)
    colmatage = max(0, (pred-55)/25*100)
    alert = "⚠️ ALERTE: Lavage chimique nécessaire!" if pred >= 72 else "✅ Fonctionnement normal" if pred < 65 else "⚠️ Surveillance renforcée"
    
    # Tableau 10 dernières données
    table_html = df.tail(10).round(2).to_html(classes='table', index=False)
    stats = f"Moyenne Pression: {df['Pression'].mean():.1f} bar | Max: {df['Pression'].max():.1f} | Min: {df['Pression'].min():.1f} | Moyenne TDS: {df['TDS'].mean():.0f} | Moyenne Temp: {df['Temperature'].mean():.1f}°C"

    inputs_html = ""
    labels = {'Temperature':'Température (°C)','Debit':'Débit (m³/j)','TDS':'TDS (mg/L)','pH':'pH','Turbidite':'Turbidité (NTU)','Conductivite':'Conductivité (µS/cm)','SDI':'SDI','Chlore':'Chlore libre (mg/L)','Pression_Entree':'Pression Entrée (bar)','Pression_Sortie':'Pression Sortie (bar)','Recovery':'Taux de Recovery (%)'}
    for k in features:
        inputs_html += f"{labels[k]}<br><input name='{k}' value='{vals[k]}'><br>"

    html = f"""
    <html><head><title>FOUKA 1 - IA Prediction</title>
    <style>body{{font-family:Arial;text-align:center;background:#eef2f7;padding:20px}}
    .card{{background:white;padding:20px;border-radius:15px;max-width:750px;margin:auto;box-shadow:0 4px 15px rgba(0,0,0,0.1)}}
    input{{padding:8px;width:70%;margin:3px;border-radius:8px;border:1px solid #ccc}}
    button{{padding:12px 30px;background:#007bff;color:white;border:none;border-radius:8px;font-size:16px;cursor:pointer}}
    .metric{{display:inline-block;background:#f8f9fa;padding:10px 15px;margin:5px;border-radius:10px}}
    .table{{margin:auto;font-size:12px;border-collapse:collapse}} .table th,.table td{{border:1px solid #ddd;padding:5px}}
    </style></head><body><div class="card">
    <h1>🌊 SDEM FOUKA 1 - DESSALEMENT</h1>
    <h3>Prédiction du Colmatage par IA - TOUS LES PARAMÈTRES</h3>
    <div><div class="metric"><b>R² = {r2:.3f}</b></div><div class="metric"><b>MAE = {mae:.2f} bar</b></div><div class="metric"><b>200 Observations</b></div></div>
    <p>{stats}</p>
    <form method="POST">{inputs_html}<br><button>PRÉDIRE 🔮</button></form>
    <h2 style="color:{color}">{pred:.1f} bar</h2><h3 style="color:{color}">{status}</h3>
    <p><b>Colmatage:</b> {colmatage:.1f}% | <b>{alert}</b></p>
    <hr><h3>📊 Corrélation avec Pression</h3><p>Temp: {corr['Temperature']:.2f} | TDS: {corr['TDS']:.2f} | SDI: {corr['SDI']:.2f} | Turbidité: {corr['Turbidite']:.2f} | pH: {corr['pH']:.2f}</p>
    <hr><h3>📋 Dernières 10 Données - Fouka 1</h3>{table_html}
    <p style="font-size:12px;color:gray">Modèle: Linear Regression | PFE Fouka 1</p>
    </div></body></html>
    """
    return render_template_string(html)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
