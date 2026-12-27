import os, io, json, math
from flask import Flask, render_template_string, request, Response, session, redirect, jsonify
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "fouka1-secret")
PASSWORD = os.environ.get("APP_PASSWORD", "FOUKA2026")

# ===== DONNEES DE REFERENCE ETAT PROPRE (a calibrer a Fouka 1) =====
QP_REF = 22000      # m3/j debit permeat propre
DELTAP_REF = 3.5    # bar
NDP_REF = 30.0      # bar
SURFACE = 30000     # m2 surface totale membranes approx

# ===== EQUATIONS REELLES =====
def equations_reelles(v):
    # 1) Pression osmotique Van't Hoff: pi = 0.00076*TDS*(T+273)/298
    pi = 0.00076 * v['TDS'] * (v['Temperature'] + 273) / 298

    # Concentration moyenne cote concentrat (facteur de concentration)
    recovery = v['Debit_Permeat'] / max(v['Debit_Alimentation'], 1) * 100
    cf = 1 / max(1 - recovery/100, 0.1)          # facteur concentration
    pi_moy = pi * (1 + cf) / 2                   # pi moyenne dans le train

    # 2) NDP = P_moyenne - P_permeat - pi_moyenne
    p_moy = (v['Pression_Entree'] + v['Pression_Sortie']) / 2
    ndp = p_moy - pi_moy

    # 3) TCF ASTM D4516
    tcf = math.exp(2700 * (1/298 - 1/(v['Temperature'] + 273)))

    # 4) Debit permeat normalise a 25C et NDP ref
    qp_norm = v['Debit_Permeat'] * (NDP_REF / max(ndp, 1)) / tcf

    # 5) Flux et permeabilite A = Jw / NDP
    jw = v['Debit_Permeat'] * 1000 / SURFACE / 24   # L/m2/h
    perm = jw / max(ndp, 1)                          # L/m2/h/bar

    # 6) DeltaP et ecarts par rapport a l'etat propre
    deltaP = v['Pression_Entree'] - v['Pression_Sortie']
    baisse_qp = (QP_REF - qp_norm) / QP_REF * 100        # %
    hausse_dp = (deltaP - DELTAP_REF) / DELTAP_REF * 100 # %

    # 7) Colmatage reel: 100% = seuil CIP FilmTec atteint
    # baisse 10% = 100, hausse DeltaP 15% = 100, on prend le pire
    col_qp = max(0, baisse_qp / 10 * 100)
    col_dp = max(0, hausse_dp / 15 * 100)
    colmatage = round(max(0, min(100, max(col_qp, col_dp))), 1)

    return {
        'pi': round(pi,2), 'pi_moy': round(pi_moy,2), 'ndp': round(ndp,2),
        'recovery_calc': round(recovery,2), 'tcf': round(tcf,3),
        'qp_norm': round(qp_norm), 'jw': round(jw,2), 'perm': round(perm,3),
        'deltaP': round(deltaP,2), 'baisse_qp': round(baisse_qp,1),
        'hausse_dp': round(hausse_dp,1), 'colmatage': colmatage
    }

# ===== DONNEES ENTRAINEMENT IA =====
# Remplace par fouka1.csv reel des que tu l'as de la station
if os.path.exists("fouka1.csv"):
    df = pd.read_csv("fouka1.csv")
    if 'DeltaP' not in df.columns:
        df['DeltaP'] = df['Pression_Entree'] - df['Pression_Sortie']
else:
    np.random.seed(42); n = 800
    d = {
        'Temperature': np.random.uniform(15,30,n),
        'Debit_Alimentation': np.random.uniform(40000,55000,n),
        'Debit_Permeat': np.random.uniform(18000,25000,n),
        'TDS': np.random.uniform(35000,39000,n),
        'pH': np.random.uniform(7.5,8.4,n),
        'Turbidite': np.random.uniform(0.1,1.5,n),
        'SDI': np.random.uniform(2,4.5,n),
        'Pression_Entree': np.random.uniform(55,65,n),
        'Pression_Sortie': np.random.uniform(50,60,n),
        'Age_Membrane': np.random.uniform(0.5,5,n),
        'Jours_Depuis_CIP': np.random.uniform(0,90,n),
    }
    d['DeltaP'] = d['Pression_Entree'] - d['Pression_Sortie']
    # Pression = pi + NDP + pertes colmatage (physique, pas hasard total)
    pi_arr = 0.00076 * d['TDS'] * (d['Temperature']+273)/298
    d['Pression'] = pi_arr + 28 + 2.5*d['SDI'] + 0.12*d['Jours_Depuis_CIP'] \
                    + 0.8*d['Age_Membrane'] + np.random.normal(0,1.2,n)
    df = pd.DataFrame(d)

features = ['Temperature','Debit_Alimentation','Debit_Permeat','TDS','pH',
            'Turbidite','SDI','Pression_Entree','Pression_Sortie',
            'Age_Membrane','Jours_Depuis_CIP','DeltaP']

X, y = df[features], df['Pression']
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(Xtr, ytr)
r2 = r2_score(yte, model.predict(Xte))
mae = mean_absolute_error(yte, model.predict(Xte))
imp = sorted(zip(features, model.feature_importances_), key=lambda x: x[1], reverse=True)

DEFAULTS = {'Temperature':22.5,'Debit_Alimentation':50400,'Debit_Permeat':22000,
 'TDS':37000,'pH':8.0,'Turbidite':0.5,'SDI':3.0,'Pression_Entree':60,
 'Pression_Sortie':55,'Age_Membrane':2,'Jours_Depuis_CIP':30}

def predict_from_dict(data):
    v = {}
    for k in DEFAULTS:
        try: v[k] = float(data.get(k, DEFAULTS[k]))
        except: v[k] = DEFAULTS[k]
    v['DeltaP'] = v['Pression_Entree'] - v['Pression_Sortie']
    pred = float(model.predict([[v[k] for k in features]])[0])
    eq = equations_reelles(v)
    c = eq['colmatage']
    if c < 70:   status, action = "MEMBRANE PROPRE", "NORMAL - Continuer production"
    elif c < 100: status, action = "COLMATAGE MODERE", "SURVEILLANCE - Preparer CIP"
    else:        status, action = "SEUIL CIP ATTEINT", "URGENT - Faire CIP (critere FilmTec)"
    return round(pred,1), eq, status, action, v

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    if not data: return jsonify({"erreur":"Envoyez du JSON"}), 400
    pred, eq, status, action, v = predict_from_dict(data)
    return jsonify({"station":"Fouka 1","pression_predite_bar":pred,
        "equations":eq,"status":status,"action":action})

@app.route('/api/health')
def health():
    return jsonify({"status":"OK","modele":"RandomForest + ASTM D4516","R2":round(float(r2),3)})

@app.route('/logout')
def logout():
    session.clear(); return redirect('/')

@app.route('/', methods=['GET','POST'])
def login():
    if session.get('logged'): return redirect('/app')
    err = ""
    if request.method == 'POST':
        if request.form.get('password') == PASSWORD:
            session['logged'] = True; return redirect('/app')
        err = "Mot de passe incorrect"
    return render_template_string("""
    <html><head><meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{font-family:Arial;background:#eef2f7;display:flex;justify-content:center;align-items:center;min-height:100vh}
    .box{background:#fff;padding:35px;border-radius:20px;text-align:center;max-width:420px;width:90%}
    input,button{width:100%;padding:14px;margin-top:12px;border-radius:12px;border:1px solid #ddd}
    button{background:#2979ff;color:#fff;font-weight:bold;border:none}</style></head>
    <body><div class="box"><h1>💧 FOUKA 1 V4</h1>
    <p>Modele Hybride: Equations Reelles + IA<br>Van't Hoff | ASTM D4516 | FilmTec</p>
    <form method="POST"><input name="password" type="password" placeholder="Mot de passe">
    <button>Se connecter</button></form><p style="color:red">{{err}}</p></div></body></html>""", err=err)

@app.route('/app', methods=['GET','POST'])
def home():
    if not session.get('logged'): return redirect('/')
    data = request.form if request.method=='POST' else {}
    pred, eq, status, action, v = predict_from_dict(data)
    c = eq['colmatage']
    color = "#00c853" if c < 70 else "#ff8f00" if c < 100 else "#d50000"
    inputs = "".join(
        f"<div><label>{k}</label><input name='{k}' value='{v[k]}'></div>"
        for k in DEFAULTS)
    html = f"""
    <html><head><meta name="viewport" content="width=device-width,initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>body{{font-family:Arial;background:#eef2f7;margin:0;padding:20px}}
    .card{{background:#fff;border-radius:16px;padding:20px;max-width:1000px;margin:15px auto}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}
    input{{width:100%;padding:9px;border:1px solid #ddd;border-radius:8px}}
    label{{font-size:11px;font-weight:bold}} button{{background:#2979ff;color:#fff;border:none;
    padding:15px;width:100%;border-radius:50px;font-weight:bold;margin-top:15px;cursor:pointer}}
    .kpi{{background:#f8f9ff;padding:15px;border-radius:12px;text-align:center}}
    .kpi b{{font-size:20px;color:#1a237e;display:block}}</style></head><body>
    <div class="card"><h1>💧 FOUKA 1 - V4 Equations Reelles</h1>
    <p>R2 IA = {r2:.3f} | MAE = {mae:.2f} bar | <a href="/logout">Deconnexion</a></p>
    <form method="POST"><div class="grid">{inputs}</div>
    <button>PREDIRE + CALCULER LES EQUATIONS</button></form></div>

    <div class="card"><h2 style="color:{color}">{status} - Colmatage {c}% du seuil CIP</h2>
    <p><b>Action:</b> {action}</p><p><b>Pression predite IA:</b> {pred} bar</p>
    <div class="grid">
      <div class="kpi"><b>{eq['pi']} bar</b>π Van't Hoff</div>
      <div class="kpi"><b>{eq['ndp']} bar</b>NDP</div>
      <div class="kpi"><b>{eq['recovery_calc']} %</b>Recovery reel</div>
      <div class="kpi"><b>{eq['tcf']}</b>TCF ASTM</div>
      <div class="kpi"><b>{eq['qp_norm']}</b>Qp normalise m3/j</div>
      <div class="kpi"><b>{eq['jw']}</b>Flux L/m2/h</div>
      <div class="kpi"><b>{eq['perm']}</b>Permeabilite A</div>
      <div class="kpi"><b>{eq['deltaP']} bar</b>DeltaP ({eq['hausse_dp']:+}%)</div>
      <div class="kpi"><b>{eq['baisse_qp']:+} %</b>Baisse Qp norm.</div>
    </div>
    <p style="font-size:13px;color:#555">Critere CIP FilmTec: baisse Qp normalise ≥ 10% OU hausse DeltaP ≥ 15%.
    Equations: π=0.00076·TDS·(T+273)/298 ; NDP=Pmoy-πmoy ; TCF=exp[2700(1/298-1/(T+273))] ;
    Qp,norm=Qp·(NDPref/NDP)/TCF</p></div>
    </body></html>"""
    return render_template_string(html)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 10000)))
