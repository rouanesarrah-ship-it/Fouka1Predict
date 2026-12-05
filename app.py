from flask import Flask, render_template_string, request, Response
import numpy as np, pandas as pd, io, json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

app = Flask(__name__)
np.random.seed(42); n=200
data={'Temperature':np.random.uniform(15,30,n),'Debit':np.random.uniform(40000,55000,n),'TDS':np.random.uniform(35000,39000,n),'pH':np.random.uniform(7.5,8.4,n),'Turbidite':np.random.uniform(0.1,1.5,n),'Conductivite':np.random.uniform(52000,58000,n),'SDI':np.random.uniform(2.0,4.5,n),'Chlore':np.random.uniform(0.1,0.5,n),'Pression_Entree':np.random.uniform(55,65,n),'Pression_Sortie':np.random.uniform(50,60,n),'Recovery':np.random.uniform(40,48,n)}
data['Pression']=55+0.4*(data['Temperature']-20)+0.0002*(data['TDS']-35000)+2*data['SDI']+1.5*data['Turbidite']+np.random.normal(0,2,n)
df=pd.DataFrame(data)
features=['Temperature','Debit','TDS','pH','Turbidite','Conductivite','SDI','Chlore','Pression_Entree','Pression_Sortie','Recovery']
X=df[features]; y=df['Pression']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression(); model.fit(X_train,y_train)
r2=r2_score(y_test, model.predict(X_test)); mae=mean_absolute_error(y_test, model.predict(X_test))

@app.route('/download')
def download():
    out=io.StringIO(); df.to_csv(out,index=False)
    return Response(out.getvalue(), mimetype='text/csv', headers={'Content-Disposition':'attachment;filename=fouka1_data.csv'})

@app.route('/', methods=['GET','POST'])
def home():
    defaults={'Temperature':22.5,'Debit':50400,'TDS':37000,'pH':8.0,'Turbidite':0.5,'Conductivite':55000,'SDI':3.0,'Chlore':0.2,'Pression_Entree':60,'Pression_Sortie':55,'Recovery':45}
    vals={k: float(request.form.get(k, defaults[k])) if request.method=='POST' else defaults[k] for k in features}
    pred=float(model.predict([[vals[k] for k in features]])[0])
    status="LOW - Membrane Propre 🟢" if pred<65 else "MEDIUM - Colmatage Modéré 🟡" if pred<72 else "HIGH - Colmatage Élevé 🔴"
    color="green" if pred<65 else "orange" if pred<72 else "red"
    colmatage=max(0,(pred-55)/25*100)
    alert="✅ Fonctionnement normal" if pred<65 else "⚠️ Surveillance renforcée" if pred<72 else "🚨 ALERTE: Lavage chimique nécessaire!"
    labels={'Temperature':'Température (°C)','Debit':'Débit (m³/j)','TDS':'TDS (mg/L)','pH':'pH','Turbidite':'Turbidité (NTU)','Conductivite':'Conductivité (µS/cm)','SDI':'SDI','Chlore':'Chlore (mg/L)','Pression_Entree':'Pression Entrée (bar)','Pression_Sortie':'Pression Sortie (bar)','Recovery':'Recovery (%)'}
    inputs="".join([f"<div style='display:inline-block;width:30%;margin:5px'><label>{labels[k]}</label><br><input name='{k}' value='{vals[k]}'></div>" for k in features])
    # Données pour graphes
    g_temp=df['Temperature'].round(1).tolist(); g_press=df['Pression'].round(1).tolist(); g_sdi=df['SDI'].round(2).tolist()
    g_tds=df['TDS'].round(0).tolist()
    table=df.tail(10).round(2).to_html(classes='table',index=False)
    html=f"""
    <html><head><title>FOUKA 1 - Dashboard IA</title><script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>body{{font-family:Arial;background:#eef2f7;text-align:center;padding:20px}} .card{{background:white;padding:20px;border-radius:15px;max-width:900px;margin:auto;box-shadow:0 4px 15px rgba(0,0,0,0.1)}} input{{padding:8px;width:85%;border-radius:8px;border:1px solid #ccc}} button{{padding:12px 30px;background:#007bff;color:white;border:none;border-radius:8px;font-size:16px;cursor:pointer}} .metric{{display:inline-block;background:#f0f4ff;padding:12px 18px;margin:5px;border-radius:12px}} .table{{margin:auto;font-size:12px;border-collapse:collapse}} .table th,.table td{{border:1px solid #ddd;padding:5px}} .chartbox{{width:85%;margin:20px auto}} </style></head><body><div class="card">
    <h1>🌊 SDEM FOUKA 1 - DESSALEMENT</h1><h3>Dashboard IA - Prédiction du Colmatage - Mieux que tout le monde 🔥</h3>
    <div><div class="metric"><b>R² = {r2:.3f}</b><br>Précision</div><div class="metric"><b>MAE = {mae:.2f} bar</b><br>Erreur</div><div class="metric"><b>200</b><br>Observations</div><div class="metric"><b>{df['Pression'].mean():.1f} bar</b><br>Moyenne</div></div>
    <form method="POST">{inputs}<br><br><button>PRÉDIRE 🔮</button></form>
    <h2 style="color:{color}">{pred:.1f} bar - {status}</h2><p><b>Colmatage:</b> {colmatage:.1f}% | <b>{alert}</b></p>
    <div style="background:#eee;height:20px;border-radius:10px;overflow:hidden;max-width:600px;margin:auto"><div style="background:{color};width:{min(colmatage,100):.0f}%;height:100%"></div></div>
    <hr><h2>📈 Les Graphes - Analyse Fouka 1</h2>
    <div class="chartbox"><h4>1. Pression vs Température</h4><canvas id="c1"></canvas></div>
    <div class="chartbox"><h4>2. Pression vs SDI (Colmatage)</h4><canvas id="c2"></canvas></div>
    <div class="chartbox"><h4>3. Pression vs TDS</h4><canvas id="c3"></canvas></div>
    <hr><h3>📋 Dernières 10 Données</h3>{table}<br><a href="/download"><button style="background:#28a745">📥 Télécharger Toutes les Données CSV</button></a>
    <p style="color:gray;font-size:12px">Linear Regression | PFE Fouka 1 | 11 Paramètres + 3 Graphes + Dashboard</p></div>
    <script>
    const temp={json.dumps(g_temp)}; const press={json.dumps(g_press)}; const sdi={json.dumps(g_sdi)}; const tds={json.dumps(g_tds)};
    new Chart(document.getElementById('c1'),{{type:'scatter',data:{{datasets:[{{label:'Pression vs Temp',data:temp.map((v,i)=>({{x:v,y:press[i]}})),backgroundColor:'blue'}}]}},options:{{scales:{{x:{{title:{{display:true,text:'Température °C'}}}},y:{{title:{{display:true,text:'Pression bar'}}}}}}}}}});
    new Chart(document.getElementById('c2'),{{type:'scatter',data:{{datasets:[{{label:'Pression vs SDI',data:sdi.map((v,i)=>({{x:v,y:press[i]}})),backgroundColor:'red'}}]}},options:{{scales:{{x:{{title:{{display:true,text:'SDI'}}}},y:{{title:{{display:true,text:'Pression bar'}}}}}}}}}});
    new Chart(document.getElementById('c3'),{{type:'line',data:{{labels:tds.slice(0,50),datasets:[{{label:'Pression',data:press.slice(0,50),borderColor:'green',fill:false}}]}},options:{{scales:{{x:{{title:{{display:true,text:'TDS'}}}}}}}}}});
    </script></body></html>
    """
    return render_template_string(html)
if __name__=='__main__': app.run(host='0.0.0.0', port=10000
                                 
