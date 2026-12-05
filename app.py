from flask import Flask, render_template_string, request, Response
import numpy as np, pandas as pd, io, json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)
np.random.seed(42)
n = 300
data = {
    'Temperature': np.random.uniform(15,30,n),
    'Debit_Alimentation': np.random.uniform(40000,55000,n),
    'Debit_Permeat': np.random.uniform(18000,25000,n),
    'TDS': np.random.uniform(35000,39000,n),
    'pH': np.random.uniform(7.5,8.4,n),
    'Turbidite': np.random.uniform(0.1,1.5,n),
    'Conductivite': np.random.uniform(52000,58000,n),
    'SDI': np.random.uniform(2.0,4.5,n),
    'Chlore': np.random.uniform(0.1,0.5,n),
    'Pression_Entree': np.random.uniform(55,65,n),
    'Pression_Sortie': np.random.uniform(50,60,n),
    'Recovery': np.random.uniform(40,48,n),
    'Rejet_Sel': np.random.uniform(99.0,99.7,n),
    'Age_Membrane': np.random.uniform(0.5,5,n),
    'Jours_Depuis_CIP': np.random.uniform(0,90,n),
    'Pression_Osmotique': np.random.uniform(25,30,n),
    'Durete': np.random.uniform(6000,7500,n),
    'Alcalinite': np.random.uniform(100,150,n),
}
data['DeltaP'] = data['Pression_Entree'] - data['Pression_Sortie']
data['Pression'] = 55 + 0.4*(data['Temperature']-20) + 2*data['SDI'] + 1.5*data['Turbidite'] + 0.08*data['Jours_Depuis_CIP'] + 0.5*data['Age_Membrane'] + np.random.normal(0,2,n)
df = pd.DataFrame(data)
features = ['Temperature','Debit_Alimentation','Debit_Permeat','TDS','pH','Turbidite','Conductivite','SDI','Chlore','Pression_Entree','Pression_Sortie','Recovery','Rejet_Sel','Age_Membrane','Jours_Depuis_CIP','Pression_Osmotique','Durete','Alcalinite','DeltaP']
X = df[features]; y = df['Pression']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LinearRegression(); model.fit(X_train,y_train)
r2 = r2_score(y_test, model.predict(X_test))
mae = mean_absolute_error(y_test, model.predict(X_test))

@app.route('/download')
def download():
    out = io.StringIO(); df.to_csv(out,index=False)
    return Response(out.getvalue(), mimetype='text/csv', headers={'Content-Disposition':'attachment;filename=fouka1_complet.csv'})

@app.route('/', methods=['GET','POST'])
def home():
    defaults = {'Temperature':22.5,'Debit_Alimentation':50400,'Debit_Permeat':22000,'TDS':37000,'pH':8.0,'Turbidite':0.5,'Conductivite':55000,'SDI':3.0,'Chlore':0.2,'Pression_Entree':60,'Pression_Sortie':55,'Recovery':45,'Rejet_Sel':99.5,'Age_Membrane':2,'Jours_Depuis_CIP':30,'Pression_Osmotique':27,'Durete':6800,'Alcalinite':120,'DeltaP':5}
    vals = {}
    for k in features:
        vals[k] = float(request.form.get(k, defaults[k])) if request.method=='POST' else defaults[k]
    pred = float(model.predict([[vals[k] for k in features]])[0])
    if pred < 65:
        status = "LOW - Membrane Propre"; color = "#28a745"; bg = "#e6f9ea"; emoji = "✅"
    elif pred < 72:
        status = "MEDIUM - Colmatage Modere"; color = "#ff9800"; bg = "#fff3e0"; emoji = "⚠️"
    else:
        status = "HIGH - Colmatage Eleve"; color = "#dc3545"; bg = "#fde8e8"; emoji = "🚨"
    colmatage = max(0, (pred-55)/25*100)
    alert = "Fonctionnement normal - Continuez la production" if pred < 65 else "Surveillance renforcee - Prevoir un controle" if pred < 72 else "ALERTE: Lavage chimique CIP necessaire rapidement !"
    labels = {'Temperature':'🌡️ Temperature (°C)','Debit_Alimentation':'💧 Debit Alimentation (m3/j)','Debit_Permeat':'💦 Debit Permeat (m3/j)','TDS':'🧂 TDS (mg/L)','pH':'⚗️ pH','Turbidite':'🌫️ Turbidite (NTU)','Conductivite':'⚡ Conductivite (µS/cm)','SDI':'📊 SDI','Chlore':'🧪 Chlore (mg/L)','Pression_Entree':'🔵 Pression Entree (bar)','Pression_Sortie':'🟢 Pression Sortie (bar)','Recovery':'♻️ Recovery (%)','Rejet_Sel':'🧼 Rejet Sel (%)','Age_Membrane':'⏳ Age Membrane (ans)','Jours_Depuis_CIP':'🧹 Jours depuis CIP','Pression_Osmotique':'🔬 Pression Osmotique (bar)','Durete':'🪨 Durete (mg/L)','Alcalinite':'💎 Alcalinite (mg/L)','DeltaP':'📈 Delta P (bar)'}
    icons = {'Temperature':'🌡️','Debit_Alimentation':'💧','Debit_Permeat':'💦','TDS':'🧂','pH':'⚗️','Turbidite':'🌫️','Conductivite':'⚡','SDI':'📊','Chlore':'🧪','Pression_Entree':'🔵','Pression_Sortie':'🟢','Recovery':'♻️','Rejet_Sel':'🧼','Age_Membrane':'⏳','Jours_Depuis_CIP':'🧹','Pression_Osmotique':'🔬','Durete':'🪨','Alcalinite':'💎','DeltaP':'📈'}
    inputs = ""
    for k in features:
        inputs += "<div class='input-box'><label>" + labels[k] + "</label><input name='" + k + "' value='" + str(vals[k]) + "'></div>"
    table = df.tail(10).round(2).to_html(classes='table', index=False)
    temp_list = json.dumps(df['Temperature'].round(1).tolist())
    press_list = json.dumps(df['Pression'].round(1).tolist())
    sdi_list = json.dumps(df['SDI'].round(2).tolist())
    cip_list = json.dumps(df['Jours_Depuis_CIP'].round(0).tolist())
    html = """
    <html><head><title>FOUKA 1 - Dashboard Pro</title><meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
    *{box-sizing:border-box;font-family:'Segoe UI',Arial,sans-serif}
    body{margin:0;background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);min-height:100vh;padding:15px}
    .card{background:white;max-width:1050px;margin:auto;border-radius:24px;overflow:hidden;box-shadow:0 25px 60px rgba(0,0,0,0.45)}
    .header{background:linear-gradient(90deg,#00c6ff,#0072ff,#6a11cb);color:white;padding:35px 20px;text-align:center}
    .header h1{font-size:34px;margin:0;letter-spacing:1px}
    .header p{opacity:0.95;font-size:15px;margin:8px 0 0}
    .badge{display:inline-block;background:rgba(255,255,255,0.25);padding:6px 14px;border-radius:50px;font-size:12px;margin-top:12px}
    .metrics{display:flex;justify-content:center;gap:12px;flex-wrap:wrap;padding:20px;background:#f8f9ff}
    .metric{background:white;border-top:4px solid #007bff;padding:14px 18px;border-radius:14px;box-shadow:0 4px 14px rgba(0,0,0,0.07);min-width:160px;text-align:center}
    .metric b{font-size:22px;color:#007bff;display:block}
    .metric span{font-size:12px;color:#777}
    .section-title{text-align:left;padding:0 25px;font-size:19px;color:#222}
    .form-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;padding:0 25px 20px}
    .input-box{background:#f8f9ff;padding:12px;border-radius:14px;border:1px solid #e6ebff;transition:0.25s}
    .input-box:hover{transform:translateY(-3px);box-shadow:0 8px 18px rgba(0,123,255,0.18);border-color:#007bff}
    .input-box label{font-size:12.5px;font-weight:700;color:#333}
    .input-box input{width:100%;padding:10px;margin-top:6px;border:1px solid #ddd;border-radius:9px;font-size:14px;outline:none}
    .input-box input:focus{border-color:#007bff;box-shadow:0 0 0 3px rgba(0,123,255,0.15)}
    .btn-wrap{text-align:center;padding-bottom:10px}
    .btn-predict{background:linear-gradient(90deg,#00c6ff,#0072ff);color:white;border:none;padding:15px 55px;font-size:18px;font-weight:800;border-radius:50px;cursor:pointer;box-shadow:0 10px 22px rgba(0,114,255,0.4)}
    .btn-predict:hover{transform:scale(1.05)}
    .result{margin:20px 25px;padding:22px;border-radius:18px;text-align:center;background:__BG__;border:2px solid __COLOR__}
    .result h2{margin:5px 0;color:__COLOR__;font-size:26px}
    .progress{background:#e9ecef;height:26px;border-radius:50px;overflow:hidden;margin:15px auto;max-width:600px}
    .progress div{height:100%;border-radius:50px;background:__COLOR__;transition:1s}
    .charts{display:grid;grid-template-columns:1fr 1fr;gap:15px;padding:0 25px}
    .chartbox{background:#fcfcff;padding:18px;border-radius:16px;border:1px solid #eee}
    .chartbox h4{margin:0 0 10px;font-size:14px;color:#444}
    .table-wrap{padding:0 25px 20px;overflow-x:auto}
    .table{width:100%;font-size:11px;border-collapse:collapse}
    .table th{background:#007bff;color:white;padding:9px}
    .table td{padding:7px;border-bottom:1px solid #eee;text-align:center}
    .table tr:nth-child(even){background:#f8f9ff}
    .footer{background:#0f2027;color:#aaa;text-align:center;padding:16px;font-size:12px}
    .btn-dl{background:#28a745;color:white;border:none;padding:12px 25px;border-radius:50px;cursor:pointer;font-weight:700}
    @media(max-width:700px){.form-grid{grid-template-columns:1fr 1fr}.charts{grid-template-columns:1fr}.header h1{font-size:26px}}
    </style></head>
    <body><div class="card">
    <div class="header"><h1>💧 FOUKA 1 - DESSALEMENT</h1><p>Intelligence Artificielle pour la Prediction du Colmatage des Membranes</p><span class="badge">✨ DASHBOARD PRO - 19 PARAMETRES - IA EN TEMPS REEL</span></div>
    <div class="metrics">
    <div class="metric"><b>__R2__</b><span>Precision R²</span></div>
    <div class="metric"><b>__MAE__ bar</b><span>Erreur Moyenne</span></div>
    <div class="metric"><b>300</b><span>Observations</span></div>
    <div class="metric"><b>19</b><span>Parametres</span></div>
    <div class="metric"><b>Linear Regression</b><span>Modele IA</span></div>
    </div>
    <h3 class="section-title">🧪 Entrez les Parametres de la Station</h3>
    <form method="POST"><div class="form-grid">__INPUTS__</div><div class="btn-wrap"><button class="btn-predict">🔮 PREDIRE LE COLMATAGE</button></div></form>
    <div class="result"><div style="font-size:40px">__EMOJI__</div><h2>__PRED__ bar - __STATUS__</h2><p><b>Colmatage estime:</b> __COL__ %</p><div class="progress"><div style="width:__COL__%"></div></div><p><b>__ALERT__</b></p></div>
    <h3 class="section-title">📊 Visualisation & Analyse</h3>
    <div class="charts">
    <div class="chartbox"><h4>🌡️ Pression vs Temperature</h4><canvas id="c1"></canvas></div>
    <div class="chartbox"><h4>📊 Pression vs SDI</h4><canvas id="c2"></canvas></div>
    <div class="chartbox" style="grid-column:span 2"><h4>🧹 Pression vs Jours depuis CIP (Lavage) - Plus le lavage est loin, plus la pression monte</h4><canvas id="c3" height="80"></canvas></div>
    </div>
    <h3 class="section-title">📋 Dernieres 10 Donnees</h3>
    <div class="table-wrap">__TABLE__</div>
    <div style="text-align:center;padding-bottom:25px"><a href="/download"><button class="btn-dl">⬇️ Telecharger Toutes les Donnees (CSV)</button></a></div>
    <div class="footer">PFE - Station de Dessalement Fouka 1 | Tipaza - Algerie | 2026 | Developpe avec IA 💙</div>
    </div>
    <script>
    var temp = __TEMP__; var press = __PRESS__; var sdi = __SDI__; var cip = __CIP__;
    var pts1 = []; for(var i=0;i<temp.length;i++){pts1.push({x:temp[i], y:press[i]});}
    var pts2 = []; for(var i=0;i<sdi.length;i++){pts2.push({x:sdi[i], y:press[i]});}
    var pts3 = []; for(var i=0;i<cip.length;i++){pts3.push({x:cip[i], y:press[i]});}
    var opt = {scales:{x:{title:{display:true,text:'Valeur'}}, y:{title:{display:true,text:'Pression (bar)'}}}};
    new Chart(document.getElementById('c1'), {type:'scatter', data:{datasets:[{label:'Pression vs Temp', data:pts1, backgroundColor:'#007bff'}]}, options:opt});
    new Chart(document.getElementById('c2'), {type:'scatter', data:{datasets:[{label:'Pression vs SDI', data:pts2, backgroundColor:'#dc3545'}]}, options:opt});
    new Chart(document.getElementById('c3'), {type:'scatter', data:{datasets:[{label:'Pression vs CIP', data:pts3, backgroundColor:'#28a745'}]}, options:opt});
    </script></body></html>
    """
    html = html.replace("__R2__", f"{r2:.3f}").replace("__MAE__", f"{mae:.2f}").replace("__INPUTS__", inputs).replace("__COLOR__", color).replace("__BG__", bg).replace("__EMOJI__", emoji).replace("__PRED__", f"{pred:.1f}").replace("__STATUS__", status).replace("__COL__", f"{colmatage:.1f}").replace("__ALERT__", alert).replace("__TABLE__", table).replace("__TEMP__", temp_list).replace("__PRESS__", press_list).replace("__SDI__", sdi_list).replace("__CIP__", cip_list)
    return render_template_string(html)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
