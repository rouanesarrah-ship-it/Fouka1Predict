
import os
import io
import joblib
import numpy as np
import pandas as pd

from flask import Flask, request, render_template_string, send_file, session, redirect
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__) 
app.secret_key = os.environ.get("SECRET_KEY")

@app.before_request
def require_login():
    if request.endpoint in ("login", "static"):
        return None
    if not session.get("authenticated"):
        return redirect("/login")

@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        password = request.form.get("password", "")
        if os.environ.get("LOGIN_PASSWORD") and password == os.environ.get("LOGIN_PASSWORD"):
            session["authenticated"] = True
            return redirect("/")
        error = "Mot de passe incorrect."

    return render_template_string("""
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Connexion - FOUKA 1</title>
        <style>
            body {font-family:Arial;background:#edf5fc;display:flex;
                  justify-content:center;align-items:center;min-height:100vh;}
            .box {background:white;padding:35px;border-radius:15px;
                  width:320px;box-shadow:0 4px 20px #ccd9e5;}
            h2 {color:#1769aa;text-align:center;}
            input,button {width:100%;padding:12px;margin-top:15px;
                          box-sizing:border-box;border-radius:7px;}
            input {border:1px solid #ddd;}
            button {background:#1769aa;color:white;border:0;cursor:pointer;}
            .error {color:#c0392b;text-align:center;}
        </style>
    </head>
    <body>
        <div class="box">
            <h2>FOUKA 1</h2>
            <p>Connexion à la plateforme</p>
            <form method="POST">
                <input type="password" name="password"
                       placeholder="Mot de passe" required>
                <button type="submit">Se connecter</button>
            </form>
            <p class="error">{{ error }}</p>
        </div>
    </body>
    </html>
    """, error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "Temperature",
    "SDI",
    "Turbidity",
    "Pressure_Drop",
    "Days_since_CIP",
    "Membrane_Age"
]

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "fouka1_random_forest.pkl"
)

model = None
model_error = None

try:
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict"):
        raise ValueError("Le fichier ne contient pas un modèle valide.")
    print("FOUKA 1 model loaded successfully.")
except Exception as e:
    model_error = str(e)
    print("MODEL LOADING ERROR:", model_error)


# --------------------------------------------------
# DEMONSTRATION DATA
# --------------------------------------------------

def generate_demo_data():
    np.random.seed(42)
    n = 500

    df = pd.DataFrame({
        "Temperature": np.random.uniform(15, 32, n),
        "SDI": np.random.uniform(1, 6, n),
        "Turbidity": np.random.uniform(0.1, 2.5, n),
        "Pressure_Drop": np.random.uniform(1, 5, n),
        "Days_since_CIP": np.random.randint(1, 121, n),
        "Membrane_Age": np.random.randint(1, 61, n)
    })

    noise = np.random.normal(0, 4, n)

    df["Fouling_Index"] = (
        3 * df["SDI"]
        + 4 * df["Turbidity"]
        + 0.20 * df["Days_since_CIP"]
        + 0.35 * df["Membrane_Age"]
        + 2 * df["Pressure_Drop"]
        + noise
    ).clip(0, 100)

    return df


demo_data = generate_demo_data()


# --------------------------------------------------
# INTERFACE
# --------------------------------------------------

HTML = """
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FOUKA 1 | Intelligent Desalination</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>
:root {
    --blue: #1769aa;
    --navy: #123653;
    --light: #edf5fc;
    --white: #ffffff;
    --text: #25394b;
    --muted: #788b9c;
    --border: #e2ebf3;
    --green: #159b75;
}

* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #f4f8fc;
    color: var(--text);
}

.sidebar {
    width: 245px;
    height: 100vh;
    position: fixed;
    left: 0;
    top: 0;
    background: white;
    border-right: 1px solid var(--border);
    padding: 25px 17px;
    overflow-y: auto;
}

.logo {
    font-size: 23px;
    font-weight: bold;
    color: var(--blue);
    padding: 10px;
    margin-bottom: 25px;
}

.logo small {
    display: block;
    font-size: 10px;
    color: var(--muted);
    margin-top: 7px;
    letter-spacing: 2px;
}

.menu-title {
    font-size: 10px;
    color: #93a4b2;
    font-weight: bold;
    margin: 22px 10px 9px;
    letter-spacing: 1px;
}

.sidebar a {
    display: block;
    padding: 12px;
    margin: 4px 0;
    color: #607587;
    text-decoration: none;
    border-radius: 9px;
    font-size: 13px;
}

.sidebar a:hover,
.sidebar a.active {
    background: #eaf3fc;
    color: var(--blue);
    font-weight: bold;
}

.main {
    margin-left: 245px;
    padding: 30px 35px;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 30px;
    gap: 15px;
}

.topbar h2 { margin: 0; color: var(--navy); }

.topbar small { color: var(--muted); }

.status {
    background: #e5f6ef;
    color: #12805c;
    padding: 9px 14px;
    border-radius: 20px;
    font-size: 12px;
}

.hero {
    background: linear-gradient(115deg, #123c60, #2184c5);
    color: white;
    border-radius: 17px;
    padding: 28px;
    margin-bottom: 24px;
}

.hero h1 { margin: 0 0 10px; font-size: 25px; }
.hero p { color: #dceeff; font-size: 13px; line-height: 1.7; }

.cards {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 24px;
}

.card, .panel {
    background: white;
    padding: 21px;
    border-radius: 13px;
    border: 1px solid var(--border);
    box-shadow: 0 3px 12px rgba(30,70,110,.035);
}

.card label {
    color: var(--muted);
    font-size: 12px;
}

.card h2 {
    color: var(--blue);
    font-size: 25px;
    margin: 13px 0 5px;
}

.card small { color: var(--muted); font-size: 11px; }

.panel { margin-bottom: 22px; }
.panel h3 { color: var(--navy); margin-top: 0; }

.grid2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}

.form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
}

input {
    width: 100%;
    padding: 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-top: 7px;
}

label { font-size: 13px; font-weight: bold; }

button, .btn {
    border: none;
    background: var(--blue);
    color: white;
    padding: 12px 20px;
    border-radius: 8px;
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
    margin-top: 15px;
}

button:hover, .btn:hover { background: var(--navy); }

.result {
    background: #eaf4fc;
    padding: 22px;
    border-radius: 12px;
    margin-top: 20px;
    color: var(--navy);
}

.result strong {
    font-size: 30px;
    color: var(--blue);
}

.warning {
    background: #fff5df;
    padding: 13px;
    border-radius: 8px;
    color: #8b651b;
    font-size: 12px;
    margin: 15px 0;
}

table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 12px; border-bottom: 1px solid var(--border); text-align: left; }
th { color: var(--blue); background: #f4f8fc; }

footer {
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    padding: 25px;
}

@media(max-width:900px) {
    .sidebar { width: 190px; }
    .main { margin-left: 190px; padding: 20px; }
    .cards { grid-template-columns: 1fr 1fr; }
}

@media(max-width:600px) {
    .sidebar { position: relative; width: 100%; height: auto; }
    .main { margin-left: 0; padding: 15px; }
    .cards, .grid2, .form-grid { grid-template-columns: 1fr; }
}
</style>
</head>

<body>

<aside class="sidebar">
    <div class="logo">
        FOUKA 1
        <small>SMART DESALINATION</small>
    </div>

    <div class="menu-title">PRINCIPAL</div>
    <a href="/app_v2" class="{{ 'active' if page=='dashboard' else '' }}">▦ Tableau de bord</a>

    <div class="menu-title">ANALYSE TECHNIQUE</div>
    <a href="/app_v2?page=hydraulique">◈ Calculs hydrauliques</a>
    <a href="/app_v2?page=membrane">◇ Performance membranaire</a>
    <a href="/app_v2?page=fouling">◉ Simulation du colmatage</a>

    <div class="menu-title">INTELLIGENCE ARTIFICIELLE</div>
    <a href="/app_v2?page=prediction">⌁ Prédiction Random Forest</a>
    <a href="/app_v2?page=importance">▥ Importance des variables</a>

    <div class="menu-title">GESTION</div>
    <a href="/app_v2?page=data">▤ Base de données</a>
    <a href="/app_v2?page=about">ⓘ À propos du projet</a>
</aside>

<main class="main">

<header class="topbar">
    <div>
        <h2>{{ title }}</h2>
        <small>Système intelligent de suivi des performances membranaires</small>
    </div>
    <span class="status">● Application expérimentale</span>
</header>

{% if page == 'dashboard' %}

<div class="hero">
    <h1>FOUKA 1 – Intelligent Monitoring</h1>
    <p>
    Plateforme expérimentale d'analyse hydraulique et de prédiction
    de l'indice de colmatage des membranes par intelligence artificielle.
    </p>
</div>

<div class="cards">
    <div class="card">
        <label>Algorithme</label>
        <h2>RF</h2>
        <small>Random Forest Regressor</small>
    </div>
    <div class="card">
        <label>Observations</label>
        <h2>500</h2>
        <small>Données simulées</small>
    </div>
    <div class="card">
        <label>Variables d'entrée</label>
        <h2>6</h2>
        <small>Paramètres opérationnels</small>
    </div>
    <div class="card">
        <label>R² expérimental</label>
        <h2>0.825</h2>
        <small>Évaluation sur données simulées</small>
    </div>
</div>

<div class="warning">
    Attention : les données et les résultats présentés sont pédagogiques
    et simulés. Ils ne représentent pas des mesures réelles de Fouka 1.
</div>

<div class="grid2">
    <div class="panel">
        <h3>Évolution simulée de la perméabilité</h3>
        <canvas id="chart1"></canvas>
    </div>
    <div class="panel">
        <h3>Paramètres du système</h3>
        <p>Technologie : Osmose inverse</p>
        <p>Modèle : Random Forest</p>
        <p>Application : Prédiction du colmatage</p>
        <p>Environnement : Prototype expérimental</p>
    </div>
</div>

{% elif page == 'prediction' %}

<div class="panel">
    <h3>Prédiction de l'indice de colmatage</h3>
    <p>Introduisez les paramètres de fonctionnement de la membrane.</p>

    {% if model_error %}
    <div class="warning">
        Le modèle n'a pas pu être chargé : {{ model_error }}
        <br>Vérifiez la compatibilité du fichier du modèle.
    </div>
    {% endif %}

    <form method="POST" action="/predict_v2">
        <div class="form-grid">
        {% for field, label, value in fields %}
            <div>
                <label>{{ label }}</label>
                <input type="number" step="any" name="{{ field }}" value="{{ value }}" required>
            </div>
        {% endfor %}
        </div>
        <button type="submit">Lancer la prédiction</button>
    </form>

    {% if prediction is not none %}
    <div class="result">
        <p>Indice prédit (valeur synthétique)</p>
        <strong>{{ prediction }}</strong>
        <p>Cette valeur n'est pas un pourcentage réel de colmatage.</p>
    </div>
    {% endif %}
</div>

{% elif page == 'hydraulique' %}

<div class="panel">
    <h3>Calculs hydrauliques</h3>
    <form method="POST" action="/hydraulic_v2">
        <div class="form-grid">
            <div><label>Débit d'alimentation Qf (m³/h)</label><input name="qf" type="number" value="1000" step="any"></div>
            <div><label>Débit de perméat Qp (m³/h)</label><input name="qp" type="number" value="450" step="any"></div>
            <div><label>Pression d'entrée (bar)</label><input name="pf" type="number" value="60" step="any"></div>
            <div><label>Pression du concentrat (bar)</label><input name="pc" type="number" value="57" step="any"></div>
        </div>
        <button type="submit">Effectuer le calcul</button>
    </form>
    {% if hydraulic %}
    <div class="result">
        <p>Débit de concentrat : <strong>{{ hydraulic.qc }} m³/h</strong></p>
        <p>Taux de récupération : <strong>{{ hydraulic.recovery }} %</strong></p>
        <p>Différence de pression : <strong>{{ hydraulic.dp }} bar</strong></p>
    </div>
    {% endif %}
</div>

{% elif page == 'membrane' %}

<div class="panel">
    <h3>Performance membranaire</h3>
    <p>Calculs illustratifs avec les données d'exemple.</p>
    <table>
    <tr><th>Indicateur</th><th>Résultat</th><th>Unité</th></tr>
    <tr><td>Flux membranaire</td><td>11.25</td><td>L/m²/h</td></tr>
    <tr><td>Perméabilité apparente</td><td>0.75</td><td>L/m²/h/bar</td></tr>
    <tr><td>Rejet apparent basé sur le TDS</td><td>99.429</td><td>%</td></tr>
    </table>
    <div class="warning">
        La NDP est supposée et la perméabilité n'est pas normalisée.
        Le TDS est utilisé comme approximation de la concentration.
    </div>
</div>

{% elif page == 'fouling' %}

<div class="panel">
    <h3>Simulation du colmatage</h3>
    <p>Relation illustrative entre l'indice de colmatage et la perméabilité.</p>
    <canvas id="chart2"></canvas>
    <div class="warning">Simulation pédagogique, non issue de mesures réelles.</div>
</div>

{% elif page == 'importance' %}

<div class="panel">
    <h3>Importance des variables</h3>
    {% if importances %}
    <canvas id="chart3"></canvas>
    <table>
    <tr><th>Variable</th><th>Importance</th></tr>
    {% for name, value in importances %}
    <tr><td>{{ name }}</td><td>{{ value }}</td></tr>
    {% endfor %}
    </table>
    {% else %}
    <div class="warning">Les importances ne sont pas disponibles. Vérifiez le modèle chargé.</div>
    {% endif %}
</div>

{% elif page == 'data' %}

<div class="panel">
    <h3>Gestion des données</h3>
    <p>Base de données pédagogique de démonstration.</p>
    <a class="btn" href="/download_csv">Télécharger le fichier CSV</a>
    <h3 style="margin-top:25px">Aperçu des données</h3>
    {{ data_table|safe }}
    <div class="warning">
        Les 500 observations sont synthétiques. Elles ne doivent pas être
        présentées comme des données de la station.
    </div>
</div>

{% elif page == 'about' %}

<div class="panel">
    <h3>À propos du projet</h3>
    <p><b>Titre :</b> Application des méthodes d'intelligence artificielle
    pour la prédiction des performances d'une station de dessalement.</p>
    <p><b>Cas d'étude :</b> Fouka 1.</p>
    <p><b>Technologie :</b> Osmose inverse.</p>
    <p><b>Algorithme :</b> Random Forest Regressor.</p>
    <p><b>Variable cible :</b> Fouling_Index.</p>
    <p><b>Variables d'entrée :</b> Température, SDI, turbidité,
    différence de pression, jours depuis CIP et âge de la membrane.</p>
    <div class="warning">
        Le prototype utilise des données simulées. Une validation sur
        des données historiques réelles est nécessaire avant toute
        application industrielle.
    </div>
</div>

{% endif %}

<footer>
FOUKA 1 | Plateforme expérimentale d'intelligence artificielle
<br>Master 2 – Hydraulique et dessalement
</footer>

</main>

<script>
const permeability = [0.75,0.71,0.66,0.60,0.54,0.47,0.39];
const fouling = [0,10,20,30,40,50,60];

function lineChart(id, labels, values, label) {
    const el = document.getElementById(id);
    if (!el) return;
    new Chart(el, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: label,
                data: values,
                borderColor: '#247db9',
                backgroundColor: 'rgba(36,125,185,.12)',
                fill: true,
                tension: .35
            }]
        },
        options: {responsive:true}
    });
}

lineChart('chart1', fouling, permeability, 'Perméabilité');
lineChart('chart2', fouling, permeability, 'Perméabilité');

const importanceLabels = {{ importance_labels|tojson }};
const importanceValues = {{ importance_values|tojson }};
const el = document.getElementById('chart3');

if (el && importanceLabels.length) {
    new Chart(el, {
        type: 'bar',
        data: {
            labels: importanceLabels,
            datasets: [{
                label: 'Importance',
                data: importanceValues,
                backgroundColor: '#3189c5'
            }]
        },
        options: {indexAxis:'y', responsive:true}
    });
}
</script>

</body>
</html>
"""


# --------------------------------------------------
# PAGE ROUTES
# --------------------------------------------------

@app.route("/")
def home():
    return dashboard()


@app.route("/app_v2")
def dashboard():
    page = request.args.get("page", "dashboard")

    titles = {
        "dashboard": "Tableau de bord",
        "prediction": "Prédiction par intelligence artificielle",
        "hydraulique": "Calculs hydrauliques",
        "membrane": "Performance membranaire",
        "fouling": "Simulation du colmatage",
        "importance": "Importance des variables",
        "data": "Base de données",
        "about": "À propos du projet"
    }

    importances = []
    if model is not None and hasattr(model, "feature_importances_"):
        importances = list(zip(
            FEATURES,
            np.round(model.feature_importances_, 4)
        ))

    return render_template_string(
        HTML,
        page=page,
        title=titles.get(page, "FOUKA 1"),
        fields=[
            ("Temperature", "Température (°C)", 25),
            ("SDI", "SDI", 4),
            ("Turbidity", "Turbidité (NTU)", 1.5),
            ("Pressure_Drop", "Différence de pression (bar)", 3.5),
            ("Days_since_CIP", "Jours depuis le dernier CIP", 60),
            ("Membrane_Age", "Âge de la membrane (mois)", 30)
        ],
        prediction=None,
        hydraulic=None,
        importances=importances,
        importance_labels=[x[0] for x in importances],
        importance_values=[float(x[1]) for x in importances],
        data_table=demo_data.head(10).to_html(
            index=False, classes="table"
        )
    )


# --------------------------------------------------
# AI PREDICTION
# --------------------------------------------------

@app.route("/predict_v2", methods=["POST"])
def predict():
    if model is None:
        return "Erreur : le modèle Random Forest n'est pas chargé.", 500

    try:
        values = [float(request.form[f]) for f in FEATURES]
        X_new = pd.DataFrame([values], columns=FEATURES)
        result = round(float(model.predict(X_new)[0]), 2)

        importances = []
        if hasattr(model, "feature_importances_"):
            importances = list(zip(
                FEATURES, np.round(model.feature_importances_, 4)
            ))

        return render_template_string(
            HTML,
            page="prediction",
            title="Prédiction par intelligence artificielle",
            fields=[
                (f, label, value)
                for f, label, value in zip(
                    FEATURES,
                    ["Température (°C)", "SDI", "Turbidité (NTU)",
                     "Différence de pression (bar)",
                     "Jours depuis CIP", "Âge membrane (mois)"],
                    values
                )
            ],
            prediction=result,
            hydraulic=None,
            importances=importances,
            importance_labels=[x[0] for x in importances],
            importance_values=[float(x[1]) for x in importances],
            data_table=demo_data.head(10).to_html(index=False)
        )
    except Exception as e:
        return "Erreur de prédiction : " + str(e), 400


# --------------------------------------------------
# HYDRAULIC CALCULATIONS
# --------------------------------------------------

@app.route("/hydraulic_v2", methods=["POST"])
def hydraulic():
    try:
        qf = float(request.form["qf"])
        qp = float(request.form["qp"])
        pf = float(request.form["pf"])
        pc = float(request.form["pc"])

        if qf <= 0 or qp < 0 or qp > qf:
            return "Débits invalides. Vérifiez Qf et Qp.", 400

        results = {
            "qc": round(qf - qp, 2),
            "recovery": round(qp / qf * 100, 2),
            "dp": round(pf - pc, 2)
        }

        importances = []
        if model is not None and hasattr(model, "feature_importances_"):
            importances = list(zip(FEATURES, model.feature_importances_))

        return render_template_string(
            HTML,
            page="hydraulique",
            title="Calculs hydrauliques",
            fields=[],
            prediction=None,
            hydraulic=results,
            importances=importances,
            importance_labels=[x[0] for x in importances],
            importance_values=[float(x[1]) for x in importances],
            data_table=demo_data.head(10).to_html(index=False)
        )
    except Exception as e:
        return "Erreur de calcul : " + str(e), 400


# --------------------------------------------------
# CSV EXPORT
# --------------------------------------------------

@app.route("/download_csv")
def download_csv():
    output = io.BytesIO()
    demo_data.to_csv(output, index=False)
    output.seek(0)

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name="FOUKA1_Demo_Data.csv"
    )


# --------------------------------------------------
# APPLICATION START
# --------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
