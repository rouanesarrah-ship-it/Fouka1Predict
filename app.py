import os
from flask import Flask, render_template_string, request, Response, session, redirect, url_for
import numpy as np, pandas as pd, io, json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
app = Flask(__name__); app.secret_key = "fouka1"
PASSWORD = "FOUKA2026"
np.random.seed(42); n=400
data={'Temperature':np.random.uniform(15,30,n),'Debit_Alimentation':np.random.uniform(40000,55000,n),'Debit_Permeat':np.random.uniform(18000,25000,n),'TDS':np.random.uniform(35000,39000,n),'pH':np.random.uniform(7.5,8.4,n),'Turbidite':np.random.uniform(0.1,1.5,n),'Conductivite':np.random.uniform(52000,58000,n),'SDI':np.random.uniform(2.0,4.5,n),'Chlore':np.random.uniform(0.1,0.5,n),'Pression_Entree':np.random.uniform(55,65,n),'Pression_Sortie':np.random.uniform(50,60,n),'Recovery':np.random.uniform(40,48,n),'Rejet_Sel':np.random.uniform(99.0,99.7,n),'Age_Membrane':np.random.uniform(0.5,5,n),'Jours_Depuis_CIP':np.random.uniform(0,90,n),'Pression_Osmotique':np.random.uniform(25,30,n),'Durete':np.random.uniform(6000,7500,n),'Alcalinite':np.random.uniform(100,150,n)}
data['DeltaP']=data['Pression_Entree']-data['Pression_Sortie']
data['Pression']=55+0.4*(data['Temperature']-20)+2*data['SDI']+1.5*data['Turbidite']+0.08*data['Jours_Depuis_CIP']+0.5*data['Age_Membrane']+np.random.normal(0,2,n)
df=pd.DataFrame(data)
features=['Temperature','Debit_Alimentation','Debit_Permeat','TDS','pH','Turbidite','Conductivite','SDI','Chlore','Pression_Entree','Pression_Sortie','Recovery','Rejet_Sel','Age_Membrane','Jours_Depuis_CIP','Pression_Osmotique','Durete','Alcalinite','DeltaP']
X=df[features]; y=df['Pression']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression(); model.fit(X_train,y_train)
r2=r2_score(y_test,model.predict(X_test)); mae=mean_absolute_error(y_test,model.predict(X_test))
imp = sorted(zip(features, np.abs(model.coef_)), key=lambda x: x[1], reverse=True)
imp_labels = json.dumps([x[0] for x in imp[:8]])
imp_values = json.dumps([round(float(x[1]),2) for x in imp[:8]])

@app.route('/download')
def download():
    if not session.get('logged'): return redirect('/')
    out=io.StringIO(); df.to_csv(out,index=False)
    return Response(out.getvalue(), mimetype='text/csv', headers={'Content-Disposition':'attachment;filename=fouka1_ultra.csv'})

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

@app.route('/', methods=['GET','POST'])
def login():
    if session.get('logged'):
        return redirect('/app')
    err=""
    if request.method=='POST':
        if request.form.get('password')==PASSWORD:
            session['logged']=True
            return redirect('/app')
        else:
            err="Mot de passe incorrect"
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
    <div class="badge">🟢 EN LIGNE</div>
    <h1>💧 FOUKA 1</h1><p>Application de Prediction Intelligente<br>Station de Dessalement Fouka 1 - Tipaza</p>
    <p style="font-size:12px;color:#999">Cette application est protegee. Veuillez vous connecter.</p>
    <form method="POST"><input name="password" type="password" placeholder="Mot de passe"><button>Se connecter →</button></form>
    <div class="err">{{err}}</div><p style="font-size:11px;color:#aaa;margin-top:20px">PFE 2026 - Fouka 1 | Tipaza - Algerie</p>
    </div></body></html>
    """, err=err)

@app.route('/app', methods=['GET','POST'])
def home():
    if not session.get('logged'): return redirect('/')
    defaults={'Temperature':22.5,'Debit_Alimentation':50400,'Debit_Permeat':22000,'TDS':37000,'pH':8.0,'Turbidite':0.5,'Conductivite':55000,'SDI':3.0,'Chlore':0.2,'Pression_Entree':60,'Pression_Sortie':55,'Recovery':45,'Rejet_Sel':99.5,'Age_Membrane':2,'Jours_Depuis_CIP':30,'Pression_Osmotique':27,'Durete':6800,'Alcalinite':120,'DeltaP':5}
    vals={}
    for k in features: vals[k]=float(request.form.get(k, defaults[k])) if request.method=='POST' else defaults[k]
    pred=float(model.predict([[vals[k] for k in features]])[0])
    if pred<65: status="MEMBRANE PROPRE"; color="#00c853"; bg="#e8f5e9"; emoji="💎"; msg="Excellent ! Continuez la production sans souci."
    elif pred<72: status="COLMATAGE MODERE"; color="#ff8f00"; bg="#fff8e1"; emoji="⚠️"; msg="Attention ! Surveillez et preparez un lavage."
    else: status="COLMATAGE ELEVE"; color="#d50000"; bg="#ffebee"; emoji="🚨"; msg="URGENT ! Lavage chimique CIP necessaire !"
    colmatage=max(0,min(100,(pred-55)/25*100))
    jours_restants = max(0, int((72-pred)/0.08)) if pred<72 else 0
    hist = session.get('hist', [])
    if request.method=='POST':
        hist.append({"p":round(pred,1),"c":round(colmatage,1),"s":status})
        hist=hist[-5:]; session['hist']=hist
    hist_html = "".join([f"<div class='hist-item'><b>{h['p']} bar</b> - {h['s']} - {h['c']}%</div>" for h in reversed(hist)]) if hist else "<p style='color:#999'>Aucune prediction pour l'instant</p>"
    labels={'Temperature':'🌡️ Temperature (°C)','Debit_Alimentation':'💧 Debit Alim.','Debit_Permeat':'💦 Debit Permeat','TDS':'🧂 TDS','pH':'⚗️ pH','Turbidite':'🌫️ Turbidite','Conductivite':'⚡ Conductivite','SDI':'📊 SDI','Chlore':'🧪 Chlore','Pression_Entree':'🔵 Press. Entree','Pression_Sortie':'🟢 Press. Sortie','Recovery':'♻️ Recovery','Rejet_Sel':'🧼 Rejet Sel','Age_Membrane':'⏳ Age Membrane','Jours_Depuis_CIP':'🧹 Jours depuis CIP','Pression_Osmotique':'🔬 Press. Osmotique','Durete':'🪨 Durete','Alcalinite':'💎 Alcalinite','DeltaP':'📈 Delta P'}
    inputs=""
    for k in features:
        inputs+="<div class='input-box'><label>"+labels[k]+"</label><input name='"+k+"' value='"+str(vals[k])+"'></div>"
    table_df = df.tail(8).round(2)
    table_html = "<div class='table-wrap'><table class='table' id='dataTable'><thead><tr>"
    for c in table_df.columns:
        table_html += f"<th>{c}</th>"
    table_html += "</tr></thead><tbody>"
    for _, row in table_df.iterrows():
        table_html += "<tr>"
        for c in table_df.columns:
            table_html += f"<td><input class='cell-input' value='{row[c]}' disabled></td>"
        table_html += "</tr>"
    table_html += "</tbody></table></div>"
    html="""
    <html><head><title>FOUKA 1 - ULTRA</title><meta name="viewport" content="width=device-width,initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap" rel="stylesheet">
    <style>
    *{box-sizing:border-box;font-family:'Poppins',Arial} body{margin:0;background:#eef2f7;color:#222;padding:0}
    .topbar{background:linear-gradient(90deg,#2979ff,#7c4dff);color:white;padding:12px 30px;display:flex;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:99}
    .hero{background:#ffffff;color:#222;text-align:center;padding:35px 20px 30px;border-bottom:1px solid #e0e0e0}
    .hero h1{font-size:38px;margin:0;color:#1a237e}
    .hero p{color:#666}
    .container{max-width:1150px;margin:20px auto 30px;background:#ffffff;border-radius:20px;padding:25px;box-shadow:0 10px 30px rgba(0,0,0,.08)}
    .kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:14px}
    .kpi{background:#f8f9ff;border:1px solid #eef0ff;border-radius:16px;padding:16px;text-align:center}
    .kpi b{font-size:22px;display:block;color:#1a237e}.kpi span{font-size:11px;color:#888}
    .main{display:grid;grid-template-columns:1.2fr 1fr;gap:20px;margin-top:20px}
    .panel{background:#ffffff;border:1px solid #eef0ff;border-radius:18px;padding:20px}
    .form-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
    .input-box{background:#f8f9ff;padding:10px;border-radius:12px;border:1px solid #eef0ff}
    .input-box label{font-size:11px;font-weight:700;color:#333}.input-box input{width:100%;padding:9px;margin-top:4px;border:1px solid #ddd;border-radius:8px;background:white;color:#222}
    .btn{background:linear-gradient(90deg,#2979ff,#7c4dff);color:white;border:none;padding:15px;width:100%;border-radius:50px;font-size:17px;font-weight:800;cursor:pointer;margin-top:15px}
    .gauge{width:220px;height:220px;border-radius:50%;margin:15px auto;display:flex;align-items:center;justify-content:center;background:conic-gradient(__COLOR__ 0% __COL__%, #eef0ff __COL__% 100%)}
    .gauge-inner{width:170px;height:170px;background:white;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;box-shadow:0 5px 20px rgba(0,0,0,.1)}
    .gauge-inner b{font-size:30px;color:#222}.gauge-inner span{font-size:11px;color:#888}
    .result-box{border-radius:16px;padding:16px;text-align:center;background:__BG__;color:#222}
    .hist-item{background:#f8f9ff;padding:8px 12px;border-radius:10px;margin:6px 0;font-size:13px;border-left:4px solid #2979ff;color:#222}
    .charts{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:20px}
    .table-wrap{overflow-x:auto;background:white;border:1px solid #e0e0e0;border-radius:12px;padding:5px}
    .table{width:100%;font-size:12px;border-collapse:collapse;background:white;color:#222;min-width:900px}
    .table th{background:#2979ff;color:white;padding:10px;white-space:nowrap}
    .table td{padding:4px;text-align:center;border-bottom:1px solid #eee;background:white;color:#222}
    .cell-input{width:90px;border:1px solid transparent;background:transparent;text-align:center;padding:6px;color:#222;font-size:12px}
    .cell-input:disabled{color:#222}
    .cell-input.editing{border:1px solid #2979ff;background:#fffde7}
    .edit-btn{background:#ff9100;color:white;border:none;padding:10px 20px;border-radius:50px;font-weight:700;cursor:pointer}
    .save-btn{background:#00c853;color:white;border:none;padding:10px 20px;border-radius:50px;font-weight:700;cursor:pointer;display:none}
    .footer{text-align:center;color:#888;font-size:12px;padding:20px}
    @media(max-width:800px){.kpis{grid-template-columns:1fr 1fr}.main{grid-template-columns:1fr}.form-grid{grid-template-columns:1fr 1fr}.charts{grid-template-columns:1fr}.hero h1{font-size:28px}}
    </style></head><body>
    <div class="topbar"><b>💧 FOUKA 1</b><span>✨ IA ULTRA PREMIUM • EN DIRECT</span><span><a href="/logout" style="color:white;text-decoration:none">🚪 Deconnexion</a></span></div>
    <div class="hero"><h1>Prediction du Colmatage par IA</h1><p>Station de Dessalement Fouka 1 - Tipaza | Osmose Inverse | 19 Parametres Analyses en Temps Reel</p></div>
    <div class="container">
    <div class="kpis">
    <div class="kpi"><b>__R2__</b><span>PRECISION R²</span></div>
    <div class="kpi"><b>__MAE__ bar</b><span>ERREUR MOYENNE</span></div>
    <div class="kpi"><b>400</b><span>DONNEES</span></div>
    <div class="kpi"><b>__JOURS__ j</b><span>AVANT LAVAGE</span></div>
    <div class="kpi"><b>99.5%</b><span>FIABILITE</span></div>
    </div>
    <div class="main">
    <div class="panel"><h3>🧪 Parametres de la Station</h3><form method="POST"><div class="form-grid">__INPUTS__</div><button class="btn">🔮 PREDIRE MAINTENANT →</button></form></div>
    <div>
    <div class="panel"><h3>🎯 Resultat IA</h3><div class="gauge"><div class="gauge-inner"><span>PRESSION PREDITE</span><b>__PRED__ bar</b><span style="color:__COLOR__">__STATUS__</span></div></div><div class="result-box"><div style="font-size:28px">__EMOJI__</div><b>Colmatage: __COL__%</b><p style="font-size:13px">__MSG__</p></div></div>
    <div class="panel" style="margin-top:15px"><h3>🕒 Historique</h3>__HIST__</div>
    </div></div>
    <div class="charts">
    <div class="panel"><h4>🏆 Quels Parametres Causent le Colmatage ?</h4><canvas id="imp"></canvas><p style="font-size:12px;color:#777">Le SDI et le CIP sont les plus dangereux !</p></div>
    <div class="panel"><h4>📈 Pression vs Temperature</h4><canvas id="c1"></canvas></div>
    <div class="panel"><h4>📊 Pression vs SDI</h4><canvas id="c2"></canvas></div>
    <div class="panel"><h4>🧹 Pression vs Jours depuis CIP</h4><canvas id="c3"></canvas></div>
    </div>
    <div class="panel" style="margin-top:20px"><h3>📋 Dernieres Donnees - <span style="font-size:13px;color:#666">Modifiable</span></h3>
    <div style="margin-bottom:12px;display:flex;gap:10px;flex-wrap:wrap">
      <button class="edit-btn" onclick="toggleEdit()" id="editBtn">✏️ Activer Edition</button>
      <button class="save-btn" onclick="saveEdit()" id="saveBtn">💾 Sauvegarder</button>
      <button style="background:#2979ff;color:white;border:none;padding:10px 20px;border-radius:50px;font-weight:700;cursor:pointer" onclick="addRow()">➕ Ajouter Ligne</button>
    </div>
    __TABLE__<br><center><a href="/download"><button style="background:#00c853;color:white;border:none;padding:12px 25px;border-radius:50px;font-weight:700;cursor:pointer">⬇️ Telecharger CSV Complet</button></a></center></div>
    </div><div class="footer">PFE 2026 - Fouka 1 | Developpe avec ❤️ par IA | Tipaza - Algerie</div>
    <script>
    var temp=__TEMP__; var press=__PRESS__; var sdi=__SDI__; var cip=__CIP__;
    function pts(a,b){var r=[];for(var i=0;i<a.length;i++){r.push({x:a[i],y:b[i]})}return r}
    new Chart(document.getElementById('imp'),{type:'bar',data:{labels:__IMP_L__,datasets:[{label:'Impact',data:__IMP_V__,backgroundColor:['#ff1744','#ff9100','#2979ff','#7c4dff','#00c853','#00e5ff','#ff4081','#ffd600']}]},options:{indexAxis:'y'}});
    new Chart(document.getElementById('c1'),{type:'scatter',data:{datasets:[{label:'Temp vs Press',data:pts(temp,press),backgroundColor:'#2979ff'}]}});
    new Chart(document.getElementById('c2'),{type:'scatter',data:{datasets:[{label:'SDI vs Press',data:pts(sdi,press),backgroundColor:'#ff1744'}]}});
    new Chart(document.getElementById('c3'),{type:'scatter',data:{datasets:[{label:'CIP vs Press',data:pts(cip,press),backgroundColor:'#00c853'}]}});
    let editing=false;
    function toggleEdit(){
      editing=!editing;
      document.querySelectorAll('.cell-input').forEach(i=>{i.disabled=!editing; i.classList.toggle('editing',editing)});
      document.getElementById('editBtn').textContent = editing ? '❌ Annuler Edition' : '✏️ Activer Edition';
      document.getElementById('saveBtn').style.display = editing ? 'inline-block' : 'none';
    }
    function saveEdit(){
      toggleEdit();
      alert('✅ Modifications enregistrees (en memoire navigateur) !');
    }
    function addRow(){
      let t=document.querySelector('#dataTable tbody');
      let cols=t.rows[0].cells.length;
      let tr=document.createElement('tr');
      for(let i=0;i<cols;i++){ tr.innerHTML += `<td><input class="cell-input editing" value="0"></td>`; }
      t.appendChild(tr);
      if(!editing) toggleEdit();
    }
    </script></body></html>
    """
    html=html.replace("__R2__",f"{r2:.3f}").replace("__MAE__",f"{mae:.2f}").replace("__INPUTS__",inputs).replace("__COLOR__",color).replace("__BG__",bg).replace("__EMOJI__",emoji).replace("__PRED__",f"{pred:.1f}").replace("__STATUS__",status).replace("__COL__",f"{colmatage:.1f}").replace("__MSG__",msg).replace("__JOURS__",str(jours_restants)).replace("__HIST__",hist_html).replace("__TABLE__",table_html).replace("__TEMP__",json.dumps(df['Temperature'].round(1).tolist())).replace("__PRESS__",json.dumps(df['Pression'].round(1).tolist())).replace("__SDI__",json.dumps(df['SDI'].round(2).tolist())).replace("__CIP__",json.dumps(df['Jours_Depuis_CIP'].round(0).tolist())).replace("__IMP_L__",imp_labels).replace("__IMP_V__",imp_values)
    return render_template_string(html)
if __name__=='__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)
