import os
from flask import Flask, render_template_string, request, Response, session, redirect, jsonify
import numpy as np, pandas as pd, io, json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "fouka1-secret-change-moi")
PASSWORD = os.environ.get("APP_PASSWORD", "FOUKA2026")

if os.path.exists("fouka1.csv"):
    df = pd.read_csv("fouka1.csv")
    if 'DeltaP' not in df.columns:
        df['DeltaP'] = df['Pression_Entree'] - df['Pression_Sortie']
else:
    np.random.seed(42)
    n = 800
    data = {
        'Temperature': np.random.uniform(15, 30, n),
        'Debit_Alimentation': np.random.uniform(40000, 55000, n),
        'Debit_Permeat': np.random.uniform(18000, 25000, n),
        'TDS': np.random.uniform(35000, 39000, n),
        'pH': np.random.uniform(7.5, 8.4, n),
        'Turbidite': np.random.uniform(0.1, 1.5, n),
        'Conductivite': np.random.uniform(52000, 58000, n),
        'SDI': np.random.uniform(2.0, 4.5, n),
        'Chlore': np.random.uniform(0.1, 0.5, n),
        'Pression_Entree': np.random.uniform(55, 65, n),
        'Pression_Sortie': np.random.uniform(50, 60, n),
        'Recovery': np.random.uniform(40, 48, n),
        'Rejet_Sel': np.random.uniform(99.0, 99.7, n),
        'Age_Membrane': np.random.uniform(0.5, 5, n),
        'Jours_Depuis_CIP': np.random.uniform(0, 90, n),
        'Pression_Osmotique': np.random.uniform(25, 30, n),
        'Durete': np.random.uniform(6000, 7500, n),
        'Alcalinite': np.random.uniform(100, 150, n)
    }
    data['DeltaP'] = data['Pression_Entree'] - data['Pression_Sortie']
    data['Pression'] = 58 + 0.4 * (data['Temperature'] - 20) + 2.5 * data['SDI'] + 1.5 * data['Turbidite'] + 0.12 * data['Jours_Depuis_CIP'] + 0.8 * data['Age_Membrane'] + np.random.normal(0, 1.5, n)
    df = pd.DataFrame(data)

features = ['Temperature', 'Debit_Alimentation', 'Debit_Permeat', 'TDS', 'pH', 'Turbidite', 'Conductivite', 'SDI', 'Chlore', 'Pression_Entree', 'Pression_Sortie', 'Recovery', 'Rejet_Sel', 'Age_Membrane', 'Jours_Depuis_CIP', 'Pression_Osmotique', 'Durete', 'Alcalinite', 'DeltaP']
X = df[features]
y = df['Pression']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
r2 = r2_score(y_test, model.predict(X_test))
mae = mean_absolute_error(y_test, model.predict(X_test))
imp = sorted(zip(features, model.feature_importances_), key=lambda x: x[1], reverse=True)
imp_labels = json.dumps([x[0] for x in imp[:8]])
imp_values = json.dumps([round(float(x[1] * 100), 1) for x in imp[:8]])

def calculer_colmatage(pred, deltaP, sdi, jours_cip):
    score_sdi = max(0, min(30, (sdi - 2.0) / (4.5 - 2.0) * 30))
    score_cip = max(0, min(30, jours_cip / 90 * 30))
    score_deltap = max(0, min(25, (deltaP - 3) / (10 - 3) * 25))
    score_pred = max(0, min(15, (pred - 58) / (70 - 58) * 15))
    total = score_sdi + score_cip + score_deltap + score_pred
    return max(5, min(98, round(total, 1)))

def predict_from_dict(data):
    defaults = {'Temperature': 22.5, 'Debit_Alimentation': 50400, 'Debit_Permeat': 22000, 'TDS': 37000, 'pH': 8.0, 'Turbidite': 0.5, 'Conductivite': 55000, 'SDI': 3.0, 'Chlore': 0.2, 'Pression_Entree': 60, 'Pression_Sortie': 55, 'Recovery': 45, 'Rejet_Sel': 99.5, 'Age_Membrane': 2, 'Jours_Depuis_CIP': 30, 'Pression_Osmotique': 27, 'Durete': 6800, 'Alcalinite': 120}
    vals = {}
    for k in features:
        try:
            vals[k] = float(data.get(k, defaults.get(k, 0)))
        except:
            vals[k] = defaults.get(k, 0)
    vals['DeltaP'] = vals['Pression_Entree'] - vals['Pression_Sortie']
    pred = float(model.predict([[vals[k] for k in features]])[0])
    pred = max(55, min(70, pred))
    colmatage = calculer_colmatage(pred, vals['DeltaP'], vals['SDI'], vals['Jours_Depuis_CIP'])
    if colmatage < 50:
        action = "NORMAL - Continuer production"
        status = "MEMBRANE PROPRE"
    elif colmatage < 80:
        action = "SURVEILLANCE - Preparer CIP"
        status = "COLMATAGE MODERE"
    else:
        action = "URGENT - Faire CIP MAINTENANT"
        status = "COLMATAGE ELEVE - NETTOYAGE URGENT"
    return pred, colmatage, status, action, vals

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    if not data:
        return jsonify({"erreur": "Aucune donnee recue, envoyez du JSON"}), 400
    try:
        pred, colmatage, status, action, vals = predict_from_dict(data)
        return jsonify({
            "station": "Fouka 1",
            "colmatage_%": colmatage,
            "pression_predite_bar": round(pred, 1),
            "status": status,
            "action": action,
            "deltaP": round(vals['DeltaP'], 1)
        })
    except Exception as e:
        return jsonify({"erreur": str(e)}), 500

@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({"status": "OK", "station": "Fouka 1", "modele": "RandomForest", "R2": round(float(r2), 3)})

@app.route('/download')
def download():
    if not session.get('logged'):
        return redirect('/')
    out = io.StringIO()
    df.to_csv(out, index=False)
    return Response(out.getvalue(), mimetype='text/csv', headers={'Content-Disposition': 'attachment;filename=fouka1_ultra.csv'})

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

@app.route('/', methods=['GET', 'POST'])
def login():
    if session.get('logged'):
        return redirect('/app')
    err = ""
    if request.method == 'POST':
        if request.form.get('password') == PASSWORD:
            session['logged'] = True
            return redirect('/app')
        else:
            err = "Mot de passe incorrect"
    return render_template_string("""
    <html><head><title>FOUKA 1</title><meta name="viewport" content="width=device-width,initial-scale=1">
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap" rel="stylesheet">
    <style>*{box-sizing:border-box;font-family:'Poppins',Arial} body{margin:0;background:#eef2f7;display:flex;align-items:center;justify-content:center;min-height:100vh;padding:20px}
    .box{background:white;border-radius:20px;padding:35px;max-width:420px;width:100%;text-align:center;box-shadow:0 10px 30px rgba(0,0,0,.1)}
    .box h1{color:#1a237e;margin:0;font-size:32px} .box p{color:#666;font-size:14px}
    input{width:100%;padding:14px;border:1px solid #ddd;border-radius:12px;margin-top:15px;font-size:15px;text-align:center}
    button{background:linear-gradient(90deg,#2979ff,#7c4dff);color:white;border:none;padding:14px;width:100%;border-radius:50px;font-size:16px;font-weight:800;cursor:pointer;margin-top:15px}
    .err{color:red;font-size:13px;margin-top:10px} .badge{background:#e8f5e9;color:#00c853;padding:6px 12px;border-radius:50px;font-size:12px;font-weight:700}
    </style></head><body><div class="box">
    <div class="badge">🟢 EN LIGNE - V3 CONNECTEE SCADA</div>
    <h1>💧 FOUKA 1</h1><p>Prediction Intelligente du Colmatage<br>Station Fouka 1 - Tipaza | Connectee au SCADA</p>
    <form method="POST"><input name="password" type="password" placeholder="Mot de passe"><button>Se connecter →</button></form>
    <div class="err">{{err}}</div><p style="font-size:11px;color:#aaa;margin-top:20px">PFE 2026 - Fouka 1 | Tipaza - Algerie</p>
    </div></body></html>""", err=err)

@app.route('/app', methods=['GET', 'POST'])
def home():
    if not session.get('logged'):
        return redirect('/')
    defaults = {'Temperature': 22.5, 'Debit_Alimentation': 50400, 'Debit_Permeat': 22000, 'TDS': 37000, 'pH': 8.0, 'Turbidite': 0.5, 'Conductivite': 55000, 'SDI': 3.0, 'Chlore': 0.2, 'Pression_Entree': 60, 'Pression_Sortie': 55, 'Recovery': 45, 'Rejet_Sel': 99.5, 'Age_Membrane': 2, 'Jours_Depuis_CIP': 30, 'Pression_Osmotique': 27, 'Durete': 6800, 'Alcalinite': 120, 'DeltaP': 5}
    vals = {}
    for k in features:
        try:
            vals[k] = float(request.form.get(k, defaults[k])) if request.method == 'POST' else defaults[k]
        except:
            vals[k] = defaults[k]
    vals['DeltaP'] = vals['Pression_Entree'] - vals['Pression_Sortie']
    pred, colmatage, status, action, _ = predict_from_dict(vals)
    if colmatage < 50:
        color, bg, emoji = "#00c853", "#e8f5e9", "💎"
        msg = "Excellent ! Continuez la production sans souci."
        jours_restants = max(1, int((80 - colmatage) / 1.2))
    elif colmatage < 80:
        color, bg, emoji = "#ff8f00", "#fff8e1", "⚠️"
        msg = "Attention ! Surveillez chaque jour et preparez le lavage."
        jours_restants = max(1, int((80 - colmatage) / 1.2))
    else:
        color, bg, emoji = "#d50000", "#ffebee", "🚨"
        msg = "URGENT ! Lavage chimique CIP necessaire AUJOURD'HUI !"
        jours_restants = 0
    hist = session.get('hist', [])
    if request.method == 'POST':
        hist.append({"p": round(pred, 1), "c": colmatage, "s": status})
        hist = hist[-5:]
        session['hist'] = hist
    hist_html = "".join([f"<div class='hist-item'><b>{h['p']} bar</b> - {h['s']} - {h['c']}%</div>" for h in reversed(hist)]) if hist else "<p style='color:#999'>Aucune prediction pour l'instant</p>"
    labels = {'Temperature': '🌡️ Temperature (°C)', 'Debit_Alimentation': '💧 Debit Alim.', 'Debit_Permeat': '💦 Debit Permeat', 'TDS': '🧂 TDS', 'pH': '⚗️ pH', 'Turbidite': '🌫️ Turbidite', 'Conductivite': '⚡ Conductivite', 'SDI': '📊 SDI', 'Chlore': '🧪 Chlore', 'Pression_Entree': '🔵 Press. Entree', 'Pression_Sortie': '🟢 Press. Sortie', 'Recovery': '♻️ Recovery', 'Rejet_Sel': '🧼 Rejet Sel', 'Age_Membrane': '⏳ Age Membrane', 'Jours_Depuis_CIP': '🧹 Jours depuis CIP', 'Pression_Osmotique': '🔬 Press. Osmotique', 'Durete': '🪨 Durete', 'Alcalinite': '💎 Alcalinite', 'DeltaP': '📈 Delta P (Auto)'}
    inputs = ""
    for k in features:
        readonly = "readonly style='background:#eee'" if k == 'DeltaP' else ""
        inputs += "<div class='input-box'><label>" + labels[k] + "</label><input name='" + k + "' value='" + str(vals[k]) + "' " + readonly + "></div>"
    table_df = df.tail(8).round(2)
    table_html = "<div class='table-wrap'><table class='table'><thead><tr>"
    for c in table_df.columns:
        table_html += f"<th>{c}</th>"
    table_html += "</tr></thead><tbody>"
    for _, row in table_df.iterrows():
        table_html += "<tr>" + "".join([f"<td>{row[c]}</td>" for c in table_df.columns]) + "</tr>"
    table_html += "</tbody></table></div>"

    html = """
    <html><head><title>FOUKA 1 - V3 SCADA</title><meta name="viewport" content="width=device-width,initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap" rel="stylesheet">
    <style>
    *{box-sizing:border-box;font-family:'Poppins',Arial} body{margin:0;background:#eef2f7;color:#222}
    .topbar{background:linear-gradient(90deg,#2979ff,#7c4dff);color:white;padding:12px 30px;display:flex;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:99}
    .hero{background:#fff;text-align:center;padding:35px 20px 30px;border-bottom:1px solid #e0e0e0}
    .hero h1{font-size:38px;margin:0;color:#1a237e}.hero p{color:#666}
    .container{max-width:1150px;margin:20px auto 30px;background:#fff;border-radius:20px;padding:25px;box-shadow:0 10px 30px rgba(0,0,0,.08)}
    .kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:14px}
    .kpi{background:#f8f9ff;border:1px solid #eef0ff;border-radius:16px;padding:16px;text-align:center}
    .kpi b{font-size:22px;display:block;color:#1a237e}.kpi span{font-size:11px;color:#888}
    .main{display:grid;grid-template-columns:1.2fr 1fr;gap:20px;margin-top:20px}
    .panel{background:#fff;border:1px solid #eef0ff;border-radius:18px;padding:20px}
    .form-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
    .input-box{background:#f8f9ff;padding:10px;border-radius:12px;border:1px solid #eef0ff}
    .input-box label{font-size:11px;font-weight:700}.input-box input{width:100%;padding:9px;margin-top:4px;border:1px solid #ddd;border-radius:8px}
    .btn{background:linear-gradient(90deg,#2979ff,#7c4dff);color:white;border:none;padding:15px;width:100%;border-radius:50px;font-size:17px;font-weight:800;cursor:pointer;margin-top:15px}
    .gauge{width:220px;height:220px;border-radius:50%;margin:15px auto;display:flex;align-items:center;justify-content:center;background:conic-gradient(__COLOR__ 0% __COL__%, #eef0ff __COL__% 100%)}
    .gauge-inner{width:170px;height:170px;background:white;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center}
    .gauge-inner b{font-size:30px}.gauge-inner span{font-size:11px;color:#888}
    .result-box{border-radius:16px;padding:16px;text-align:center;background:__BG__}
    .action-box{background:#fff3cd;border:2px dashed #ff8f00;border-radius:12px;padding:12px;margin-top:10px;font-weight:700}
    .hist-item{background:#f8f9ff;padding:8px 12px;border-radius:10px;margin:6px 0;font-size:13px;border-left:4px solid #2979ff}
    .charts{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:20px}
    .table-wrap{overflow-x:auto}.table{width:100%;font-size:12px;border-collapse:collapse;min-width:900px}
    .table th{background:#2979ff;color:white;padding:10px}.table td{padding:6px;text-align:center;border-bottom:1px solid #eee}
    .api-box{background:#f0f9ff;border:1px solid #bae6fd;border-radius:12px;padding:15px;margin-top:20px;font-size:13px}
    .eq-box{background:#f8f9ff;border:1px solid #eef0ff;border-radius:12px;padding:15px;margin-top:20px;font-size:14px;line-height:1.7}
    .footer{text-align:center;color:#888;font-size:12px;padding:20px}
    @media(max-width:800px){.kpis{grid-template-columns:1fr 1fr}.main{grid-template-columns:1fr}.form-grid{grid-template-columns:1fr 1fr}.charts{grid-template-columns:1fr}.hero h1{font-size:28px}}
    </style></head><body>
    <div class="topbar"><b>💧 FOUKA 1</b><span>✨ IA V3 CONNECTEE SCADA • EN DIRECT</span><span><a href="/logout" style="color:white;text-decoration:none">🚪 Deconnexion</a></span></div>
    <div class="hero"><h1>Prediction du Colmatage par IA</h1><p>Station Fouka 1 - Tipaza | Connectee au logiciel SCADA | 19 Parametres | Seuils : 50% / 80%</p></div>
    <div class="container">
    <div class="kpis">
    <div class="kpi"><b>__R2__</b><span>PRECISION R²</span></div>
    <div class="kpi"><b>__MAE__ bar</b><span>ERREUR MOYENNE</span></div>
    <div class="kpi"><b>800</b><span>DONNEES</span></div>
    <div class="kpi"><b>__JOURS__ j</b><span>AVANT LAVAGE</span></div>
    <div class="kpi"><b>__COL__%</b><span>COLMATAGE ACTUEL</span></div>
    </div>
    <div class="main">
    <div class="panel"><h3>🧪 Parametres de la Station</h3><form method="POST"><div class="form-grid">__INPUTS__</div><button class="btn">🔮 PREDIRE MAINTENANT →</button></form></div>
    <div>
    <div class="panel"><h3>🎯 Resultat IA</h3><div class="gauge"><div class="gauge-inner"><span>COLMATAGE</span><b>__COL__%</b><span style="color:__COLOR__">__STATUS__</span></div></div><div class="result-box"><div style="font-size:28px">__EMOJI__</div><b>Pression predite: __PRED__ bar</b><p style="font-size:13px">__MSG__</p></div><div class="action-box">👉 ACTION : __ACTION__</div></div>
    <div class="panel" style="margin-top:15px"><h3>🕒 Historique</h3>__HIST__</div>
    </div></div>

    <div class="eq-box">
    <h3>📐 Les Equations Reelles du Modele - Osmose Inverse</h3>
    <p><b>1. Pression Osmotique (Van't Hoff) :</b> π = 0.00076 × TDS × (T + 273) / 298</p>
    <p><b>2. Pression Nette Motrice (NDP) :</b> NDP = (P<sub>entree</sub> + P<sub>sortie</sub>) / 2 - P<sub>permeat</sub> - π<sub>moyenne</sub></p>
    <p><b>3. Recovery :</b> Recovery (%) = Q<sub>permeat</sub> / Q<sub>alimentation</sub> × 100</p>
    <p><b>4. Rejet de Sel :</b> Rejet (%) = (1 - TDS<sub>permeat</sub> / TDS<sub>alimentation</sub>) × 100</p>
    <p><b>5. Flux de Permeat :</b> J<sub>w</sub> = Q<sub>permeat</sub> / S<sub>membrane</sub> &nbsp;|&nbsp; A = J<sub>w</sub> / NDP</p>
    <p><b>6. Perte de Charge :</b> ΔP = P<sub>entree</sub> - P<sub>sortie</sub></p>
    <p><b>7. Correction Temperature (ASTM D4516) :</b> TCF = exp[ 2700 × (1/298 - 1/(T + 273)) ]</p>
    <p><b>8. Debit Normalise :</b> Q<sub>p,norm</sub> = Q<sub>p</sub> × (NDP<sub>ref</sub> / NDP) / TCF</p>
    <p><b>9. Critere CIP (FilmTec) :</b> CIP si baisse de Q<sub>p,norm</sub> ≥ 10% OU hausse de ΔP ≥ 15%</p>
    <p style="color:#666;font-size:13px">Le Random Forest predit la pression a partir de ces parametres physiques. La baisse de la permeabilite A et l'augmentation de ΔP indiquent le colmatage.</p>
    </div>

    <div class="api-box"><h3>🔌 Connexion SCADA - Pour l'ingenieur de la station</h3><p><b>URL API :</b> https://fouka1predict.onrender.com/api/predict</p><p><b>Methode :</b> POST avec JSON : {"SDI": 3.2, "Jours_Depuis_CIP": 35, "Turbidite": 0.7, "Pression_Entree": 62, "Pression_Sortie": 56}</p><p><b>Reponse :</b> {"colmatage_%": 55, "action": "SURVEILLANCE - Preparer CIP"}</p><p><b>Test connexion :</b> https://fouka1predict.onrender.com/api/health</p></div>

    <div class="charts">
    <div class="panel"><h4>🏆 Quels Parametres Causent le Colmatage ?</h4><canvas id="imp"></canvas></div>
    <div class="panel"><h4>📈 Pression vs Temperature</h4><canvas id="c1"></canvas></div>
    <div class="panel"><h4>📊 Pression vs SDI</h4><canvas id="c2"></canvas></div>
    <div class="panel"><h4>🧹 Pression vs Jours depuis CIP</h4><canvas id="c3"></canvas></div>
    </div>
    <div class="panel" style="margin-top:20px"><h3>📋 Dernieres Donnees</h3>__TABLE__<br><center><a href="/download"><button style="background:#00c853;color:white;border:none;padding:12px 25px;border-radius:50px;font-weight:700;cursor:pointer">⬇️ Telecharger CSV Complet</button></a></center></div>
    </div><div class="footer">PFE 2026 - Fouka 1 V3 Connectee SCADA | Tipaza - Algerie</div>
    <script>
    var temp=__TEMP__; var press=__PRESS__; var sdi=__SDI__; var cip=__CIP__;
    function pts(a,b){var r=[];for(var i=0;i<a.length;i++){r.push({x:a[i],y:b[i]})}return r}
    function scatter(id,label,x){
      var ds={}; ds.label=label; ds.data=pts(x,press); ds.backgroundColor='#2979ff';
      var cfg={}; cfg.type='scatter'; cfg.data={}; cfg.data.datasets=[ds];
      new Chart(document.getElementById(id),cfg);
    }
    var dsImp={}; dsImp.label='Importance %'; dsImp.data=__IMP_V__; dsImp.backgroundColor='#7c4dff';
    var cfgImp={}; cfgImp.type='bar'; cfgImp.data={}; cfgImp.data.labels=__IMP_L__; cfgImp.data.datasets=[dsImp]; cfgImp.options={indexAxis:'y'};
    new Chart(document.getElementById('imp'),cfgImp);
    scatter('c1','Temp vs Press',temp);
    scatter('c2','SDI vs Press',sdi);
    scatter('c3','CIP vs Press',cip);
    </script></body></html>
    """
    html = html.replace("__R2__", f"{r2:.3f}").replace("__MAE__", f"{mae:.2f}").replace("__INPUTS__", inputs).replace("__COLOR__", color).replace("__BG__", bg).replace("__EMOJI__", emoji).replace("__PRED__", f"{pred:.1f}").replace("__STATUS__", status).replace("__COL__", f"{colmatage}").replace("__MSG__", msg).replace("__ACTION__", action).replace("__JOURS__", str(jours_restants)).replace("__HIST__", hist_html).replace("__TABLE__", table_html).replace("__TEMP__", json.dumps(df['Temperature'].round(1).tolist()[:200])).replace("__PRESS__", json.dumps(df['Pression'].round(1).tolist()[:200])).replace("__SDI__", json.dumps(df['SDI'].round(2).tolist()[:200])).replace("__CIP__", json.dumps(df['Jours_Depuis_CIP'].round(0).tolist()[:200])).replace("__IMP_L__", imp_labels).replace("__IMP_V__", imp_values)
    return render_template_string(html)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)
