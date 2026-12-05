from flask import Flask, render_template_string, request, Response
import numpy as np, pandas as pd, io, json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)
np.random.seed(42)
n = 200
data = {
    'Temperature': np.random.uniform(15,30,n),
    'Debit': np.random.uniform(40000,55000,n),
    'TDS': np.random.uniform(35000,39000,n),
    'pH': np.random.uniform(7.5,8.4,n),
    'Turbidite': np.random.uniform(0.1,1.5,n),
    'Conductivite': np.random.uniform(52000,58000,n),
    'SDI': np.random.uniform(2.0,4.5,n),
    'Chlore': np.random.uniform(0.1,0.5,n),
    'Pression_Entree': np.random.uniform(55,65,n),
    'Pression_Sortie': np.random.uniform(50,60,n),
    'Recovery': np.random.uniform(40,48,n),
}
data['Pression'] = 55 + 0.4*(data['Temperature']-20) + 0.0002*(data['TDS']-35000) + 2*data['SDI'] + 1.5*data['Turbidite'] + np.random.normal(0,2,n)
df = pd.DataFrame(data)
features = ['Temperature','Debit','TDS','pH','Turbidite','Conductivite','SDI','Chlore','Pression_Entree','Pression_Sortie','Recovery']
X = df[features]; y = df['Pression']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LinearRegression(); model.fit(X_train,y_train)
r2 = r2_score(y_test, model.predict(X_test))
mae = mean_absolute_error(y_test, model.predict(X_test))

@app.route('/download')
def download():
    out = io.StringIO(); df.to_csv(out,index=False)
    return Response(out.getvalue(), mimetype='text/csv', headers={'Content-Disposition':'attachment;filename=fouka1_data.csv'})

@app.route('/', methods=['GET','POST'])
def home():
    defaults = {'Temperature':22.5,'Debit':50400,'TDS':37000,'pH':8.0,'Turbidite':0.5,'Conductivite':55000,'SDI':3.0,'Chlore':0.2,'Pression_Entree':60,'Pression_Sortie':55,'Recovery':45}
    vals = {}
    for k in features:
        vals[k] = float(request.form.get(k, defaults[k])) if request.method=='POST' else defaults[k]
    pred = float(model.predict([[vals[k] for k in features]])[0])
    if pred < 65:
        status = "LOW - Membrane Propre"; color = "green"
    elif pred < 72:
        status = "MEDIUM - Colmatage Modere"; color = "orange"
    else:
        status = "HIGH - Colmatage Eleve"; color = "red"
    colmatage = max(0, (pred-55)/25*100)
    alert = "Fonctionnement normal" if pred < 65 else "Surveillance renforcee" if pred < 72 else "ALERTE: Lavage chimique necessaire!"
    labels = {'Temperature':'Temperature (C)','Debit':'Debit (m3/j)','TDS':'TDS (mg/L)','pH':'pH','Turbidite':'Turbidite (NTU)','Conductivite':'Conductivite','SDI':'SDI','Chlore':'Chlore (mg/L)','Pression_Entree':'Pression Entree (bar)','Pression_Sortie':'Pression Sortie (bar)','Recovery':'Recovery (%)'}
    inputs = ""
    for k in features:
        inputs += "<div style='display:inline-block;width:30%;margin:5px'><label>" + labels[k] + "</label><br><input name='" + k + "' value='" + str(vals[k]) + "'></div>"
    table = df.tail(10).round(2).to_html(classes='table', index=False)
    temp_list = json.dumps(df['Temperature'].round(1).tolist())
    press_list = json.dumps(df['Pression'].round(1).tolist())
    sdi_list = json.dumps(df['SDI'].round(2).tolist())
    html = """
    <html><head><title>FOUKA 1 - Dashboard IA</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>body{font-family:Arial;background:#eef2f7;text-align:center;padding:20px} .card{background:white;padding:20px;border-radius:15px;max-width:900px;margin:auto} input{padding:8px;width:85%;border-radius:8px;border:1px solid #ccc} button{padding:12px 30px;background:#007bff;color:white;border:none;border-radius:8px;font-size:16px;cursor:pointer} .metric{display:inline-block;background:#f0f4ff;padding:12px 18px;margin:5px;border-radius:12px} .table{margin:auto;font-size:12px;border-collapse:collapse} .table th,.table td{border:1px solid #ddd;padding:5px} .chartbox{width:85%;margin:20px auto}</style>
    </head><body><div class="card">
    <h1>FOUKA 1 - DESSALEMENT</h1><h3>Dashboard IA - Prediction du Colmatage</h3>
    <div><div class="metric"><b>R2 = __R2__</b></div><div class="metric"><b>MAE = __MAE__ bar</b></div><div class="metric"><b>200 Observations</b></div></div>
    <form method="POST">__INPUTS__<br><br><button>PREDIRE</button></form>
    <h2 style="color:__COLOR__">__PRED__ bar - __STATUS__</h2>
    <p><b>Colmatage:</b> __COL__ % | <b>__ALERT__</b></p>
    <hr><h2>Les Graphes - Analyse Fouka 1</h2>
    <div class="chartbox"><h4>1. Pression vs Temperature</h4><canvas id="c1"></canvas></div>
    <div class="chartbox"><h4>2. Pression vs SDI</h4><canvas id="c2"></canvas></div>
    <hr><h3>Dernieres 10 Donnees</h3>__TABLE__<br><a href="/download"><button style="background:#28a745">Telecharger Toutes les Donnees CSV</button></a>
    </div>
    <script>
    var temp = __TEMP__; var press = __PRESS__; var sdi = __SDI__;
    var pts1 = []; for(var i=0;i<temp.length;i++){pts1.push({x:temp[i], y:press[i]});}
    var pts2 = []; for(var i=0;i<sdi.length;i++){pts2.push({x:sdi[i], y:press[i]});}
    new Chart(document.getElementById('c1'), {type:'scatter', data:{datasets:[{label:'Pression vs Temp', data:pts1, backgroundColor:'blue'}]}});
    new Chart(document.getElementById('c2'), {type:'scatter', data:{datasets:[{label:'Pression vs SDI', data:pts2, backgroundColor:'red'}]}});
    </script></body></html>
    """
    html = html.replace("__R2__", f"{r2:.3f}").replace("__MAE__", f"{mae:.2f}").replace("__INPUTS__", inputs).replace("__COLOR__", color).replace("__PRED__", f"{pred:.1f}").replace("__STATUS__", status).replace("__COL__", f"{colmatage:.1f}").replace("__ALERT__", alert).replace("__TABLE__", table).replace("__TEMP__", temp_list).replace("__PRESS__", press_list).replace("__SDI__", sdi_list)
    return render_template_string(html)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
