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
          
<style>
:root {
    --navy: #102f50;
    --blue: #1769aa;
    --cyan: #20b8c5;
    --light: #f2f7fc;
    --white: #ffffff;
    --text: #263b50;
    --muted: #7b8da0;
    --border: #e5edf5;
    --green: #159b75;
    --shadow: 0 8px 28px rgba(24, 63, 100, .07);
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: "Segoe UI", Arial, sans-serif;
    background: #f3f7fb;
    color: var(--text);
}

/* SIDEBAR */
.sidebar {
    width: 255px;
    height: 100vh;
    position: fixed;
    left: 0;
    top: 0;
    background: #fff;
    border-right: 1px solid var(--border);
    padding: 28px 18px;
    overflow-y: auto;
    box-shadow: 3px 0 18px rgba(20, 55, 90, .035);
    z-index: 10;
}

.logo {
    font-size: 26px;
    font-weight: 800;
    color: var(--navy);
    padding: 12px;
    margin-bottom: 34px;
    letter-spacing: 1px;
}

.logo small {
    display: block;
    font-size: 10px;
    color: var(--cyan);
    margin-top: 8px;
    letter-spacing: 2.5px;
}

.menu-title {
    font-size: 10px;
    color: #9aabba;
    font-weight: 800;
    margin: 25px 12px 10px;
    letter-spacing: 1.5px;
}

.sidebar a {
    display: block;
    padding: 13px 14px;
    margin: 5px 0;
    color: #657b90;
    text-decoration: none;
    border-radius: 10px;
    font-size: 13px;
    transition: .2s;
}

.sidebar a:hover,
.sidebar a.active {
    background: linear-gradient(100deg, #e8f3fc, #effbfc);
    color: var(--blue);
    font-weight: 700;
    border-left: 3px solid var(--cyan);
}

/* MAIN CONTENT */
.main {
    margin-left: 255px;
    padding: 32px 38px;
    min-height: 100vh;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 30px;
    gap: 15px;
}

.topbar h2 {
    margin: 0 0 7px;
    color: var(--navy);
    font-size: 25px;
    font-weight: 750;
}

.topbar small {
    color: var(--muted);
    font-size: 12px;
}

.status {
    background: #e6f7f2;
    color: #12805c;
    padding: 10px 16px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
}

/* HERO */
.hero {
    background: linear-gradient(120deg, #102f50, #1769aa 70%, #20aebc);
    color: white;
    border-radius: 19px;
    padding: 35px;
    margin-bottom: 25px;
    box-shadow: 0 12px 30px rgba(23, 105, 170, .16);
}

.hero h1 {
    margin: 0 0 12px;
    font-size: 27px;
}

.hero p {
    color: #e0f1ff;
    font-size: 13px;
    line-height: 1.8;
    max-width: 680px;
}

/* CIRCULAR INDICATORS */
.indicators-grid {
    display: grid !important;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 20px;
    margin: 25px 0;
    width: 100%;
    visibility: visible;
    opacity: 1;
}

.indicator-card {
    display: block;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px 12px;
    text-align: center;
    box-shadow: var(--shadow);
    transition: transform .2s;
}

.indicator-card:hover {
    transform: translateY(-4px);
}

.indicator-card h3 {
    color: var(--navy);
    font-size: 14px;
    min-height: 36px;
}

.gauge {
    width: 125px;
    height: 125px;
    border-radius: 50%;
    margin: 18px auto;
    display: flex !important;
    align-items: center;
    justify-content: center;
    position: relative;
    visibility: visible;
}

.gauge-green {
    background: conic-gradient(
        var(--green) 0deg 270deg,
        #e8f1ed 270deg 360deg
    );
}

.gauge-orange {
    background: conic-gradient(
        #f0a43a 0deg 220deg,
        #f5eee3 220deg 360deg
    );
}

.gauge-red {
    background: conic-gradient(
        #df5b5b 0deg 190deg,
        #f5e8e8 190deg 360deg
    );
}

.gauge::before {
    content: "";
    position: absolute;
    width: 94px;
    height: 94px;
    background: white;
    border-radius: 50%;
}

.gauge-value {
    position: relative;
    z-index: 1;
    font-size: 21px;
    font-weight: 800;
    color: var(--navy);
}

.indicator-card p {
    color: var(--muted);
    font-size: 11px;
}

/* STATISTICS CARDS */
.cards {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 17px;
    margin-bottom: 25px;
}

.card,
.panel {
    background: white;
    padding: 23px;
    border-radius: 16px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    transition: transform .2s, box-shadow .2s;
}

.card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 28px rgba(24, 63, 100, .10);
}

.card label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
}

.card h2 {
    color: var(--blue);
    font-size: 29px;
    margin: 14px 0 7px;
    font-weight: 800;
}

.card small {
    color: var(--muted);
    font-size: 11px;
}

/* PANELS AND GRIDS */
.panel {
    margin-bottom: 24px;
    padding: 27px;
}

.panel h3 {
    color: var(--navy);
    margin: 0 0 18px;
    font-size: 17px;
}

.grid2,
.form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 21px;
}

/* FORMS */
input {
    width: 100%;
    padding: 13px 14px;
    border: 1px solid #dce6ef;
    border-radius: 9px;
    margin-top: 8px;
    background: #fbfdff;
    color: var(--text);
    font-size: 13px;
    outline: none;
}

input:focus {
    border-color: var(--blue);
    box-shadow: 0 0 0 3px rgba(23, 105, 170, .09);
}

label {
    font-size: 12px;
    font-weight: 700;
    color: #526a80;
}

/* BUTTONS */
button,
.btn {
    border: none;
    background: linear-gradient(110deg, #1769aa, #159eae);
    color: white;
    padding: 13px 23px;
    border-radius: 9px;
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
    margin-top: 19px;
    font-size: 13px;
    font-weight: 700;
    transition: .2s;
}

button:hover,
.btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(23, 105, 170, .2);
}

/* RESULTS */
.result {
    background: linear-gradient(120deg, #eaf5fd, #edfbfa);
    padding: 25px;
    border-radius: 14px;
    margin-top: 22px;
    color: var(--navy);
    border: 1px solid #dceef5;
}

.result strong {
    font-size: 34px;
    color: var(--blue);
    display: inline-block;
    margin: 8px 0;
}

.warning {
    background: #fff8e9;
    padding: 15px 18px;
    border-radius: 10px;
    color: #87651e;
    font-size: 12px;
    line-height: 1.7;
    margin: 16px 0;
    border-left: 4px solid #e6b84e;
}

/* TABLES */
table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    background: white;
    border-radius: 10px;
    overflow: hidden;
}

th,
td {
    padding: 14px;
    border-bottom: 1px solid var(--border);
    text-align: left;
}

th {
    color: var(--navy);
    background: #edf5fb;
    font-weight: 700;
}

tr:hover td {
    background: #f7fbff;
}

canvas {
    max-width: 100%;
}

/* FOOTER */
footer {
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    padding: 30px;
    line-height: 1.8;
}

/* RESPONSIVE DESIGN */
@media(max-width:1100px) {
    .cards,
    .indicators-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media(max-width:800px) {
    .sidebar {
        width: 100%;
        height: auto;
        position: relative;
    }

    .main {
        margin-left: 0;
        padding: 20px;
    }

    .grid2,
    .form-grid {
        grid-template-columns: 1fr;
    }
}

@media(max-width:550px) {
    .cards,
    .indicators-grid {
        grid-template-columns: 1fr;
    }

    .topbar {
        align-items: flex-start;
        flex-direction: column;
    }

    .hero {
        padding: 23px;
    }
}
</style>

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
    --navy: #102f50;
    --cyan: #22b8c7;
    --light: #f1f6fb;
    --white: #ffffff;
    --text: #263b50;
    --muted: #7b8da0;
    --border: #e3ebf3;
    --green: #159b75;
    --shadow: 0 8px 28px rgba(16,47,80,.07);
}

* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: "Segoe UI", Arial, sans-serif;
    background: var(--light);
    color: var(--text);
}

.sidebar {
    width: 260px;
    height: 100vh;
    position: fixed;
    left: 0;
    top: 0;
    background: white;
    border-right: 1px solid var(--border);
    padding: 28px 18px;
    overflow-y: auto;
    box-shadow: 4px 0 20px rgba(16,47,80,.035);
    z-index: 10;
}

.logo {
    font-size: 27px;
    font-weight: 800;
    color: var(--navy);
    padding: 12px;
    margin-bottom: 35px;
    letter-spacing: 1px;
}

.logo small {
    display: block;
    font-size: 10px;
    color: var(--cyan);
    margin-top: 8px;
    letter-spacing: 2.5px;
}

.menu-title {
    font-size: 10px;
    color: #91a3b4;
    font-weight: 800;
    margin: 25px 12px 10px;
    letter-spacing: 1.4px;
}

.sidebar a {
    display: block;
    padding: 13px 14px;
    margin: 5px 0;
    color: #657b90;
    text-decoration: none;
    border-radius: 10px;
    font-size: 13px;
    transition: .2s;
}

.sidebar a:hover,
.sidebar a.active {
    background: linear-gradient(100deg,#e8f3fc,#edfbfc);
    color: var(--blue);
    font-weight: 700;
    border-left: 3px solid var(--cyan);
}

.main {
    margin-left: 260px;
    padding: 34px 40px;
    min-height: 100vh;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 30px;
    gap: 15px;
}

.topbar h2 {
    margin: 0;
    color: var(--navy);
    font-size: 26px;
    font-weight: 750;
}

.topbar small {
    color: var(--muted);
    font-size: 12px;
}

.status {
    background: #e5f6ef;
    color: #12805c;
    padding: 10px 16px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
}

.hero {
    background: linear-gradient(120deg,#102f50,#1769aa 65%,#20aebc);
    color: white;
    border-radius: 20px;
    padding: 36px;
    margin-bottom: 26px;
    box-shadow: 0 12px 30px rgba(23,105,170,.15);
}

.hero h1 {
    margin: 0 0 12px;
    font-size: 28px;
}

.hero p {
    color: #e0f1ff;
    font-size: 13px;
    line-height: 1.8;
}

.cards {
    display: grid;
    grid-template-columns: repeat(4,minmax(0,1fr));
    gap: 18px;
    margin-bottom: 26px;
}

.card, .panel {
    background: white;
    padding: 25px;
    border-radius: 17px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    transition: .2s;
}

.card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 28px rgba(16,47,80,.10);
}

.card label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
}

.card h2 {
    color: var(--blue);
    font-size: 29px;
    margin: 15px 0 7px;
}

.card small {
    color: var(--muted);
    font-size: 11px;
}

.panel {
    margin-bottom: 24px;
}

.panel h3 {
    color: var(--navy);
    margin-top: 0;
    font-size: 18px;
}

.grid2, .form-grid {
    display: grid;
    grid-template-columns: repeat(2,minmax(0,1fr));
    gap: 20px;
}

input {
    width: 100%;
    padding: 13px 14px;
    border: 1px solid var(--border);
    border-radius: 9px;
    margin-top: 8px;
    background: #fbfdff;
}

input:focus {
    outline: none;
    border-color: var(--blue);
    box-shadow: 0 0 0 3px rgba(23,105,170,.09);
}

label {
    font-size: 12px;
    font-weight: 700;
    color: #526a80;
}

button, .btn {
    border: none;
    background: linear-gradient(110deg,#1769aa,#159eae);
    color: white;
    padding: 13px 23px;
    border-radius: 9px;
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
    margin-top: 17px;
    font-weight: 700;
    transition: .2s;
}

button:hover, .btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(23,105,170,.2);
}

.result {
    background: linear-gradient(120deg,#eaf5fd,#edfbfa);
    padding: 26px;
    border-radius: 15px;
    margin-top: 22px;
    color: var(--navy);
    border: 1px solid #dceef5;
}

.result strong {
    font-size: 34px;
    color: var(--blue);
}

.warning {
    background: #fff8e9;
    padding: 15px 18px;
    border-radius: 10px;
    color: #87651e;
    font-size: 12px;
    line-height: 1.7;
    margin: 16px 0;
    border-left: 4px solid #e6b84e;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    background: white;
    border-radius: 10px;
    overflow: hidden;
}

th, td {
    padding: 14px;
    border-bottom: 1px solid var(--border);
    text-align: left;
}

th {
    color: var(--navy);
    background: #edf5fb;
}

tr:hover td { background: #f7fbff; }

footer {
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    padding: 30px;
}

@media(max-width:1100px) {
    .cards { grid-template-columns: repeat(2,1fr); }
}

@media(max-width:800px) {
    .sidebar {
        width: 100%;
        height: auto;
        position: relative;
    }
    .main {
        margin-left: 0;
        padding: 20px;
    }
    .grid2, .form-grid { grid-template-columns: 1fr; }
}

@media(max-width:550px) {
    .cards { grid-template-columns: 1fr; }
    .topbar {
        align-items: flex-start;
        flex-direction: column;
    }
    .hero { padding: 24px; }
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
<div class="indicators-grid">

    <div class="indicator-card">
        <h3>Taux de récupération</h3>
        <div class="gauge gauge-green">
            <div class="gauge-value">45%</div>
        </div>
        <p>Valeur illustrative</p>
    </div>

    <div class="indicator-card">
        <h3>Pression différentielle</h3>
        <div class="gauge gauge-orange">
            <div class="gauge-value">3 bar</div>
        </div>
        <p>Valeur illustrative</p>
    </div>

    <div class="indicator-card">
        <h3>Flux membranaire</h3>
        <div class="gauge gauge-red">
            <div class="gauge-value">11.25</div>
        </div>
        <p>L/m²/h – Valeur illustrative</p>
    </div>

    <div class="indicator-card">
        <h3>Rejet apparent des sels</h3>
        <div class="gauge gauge-green">
            <div class="gauge-value">99.43%</div>
        </div>
        <p>Valeur illustrative</p>
    </div>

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
<br>Master 2 – Ressources en hydraulique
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
