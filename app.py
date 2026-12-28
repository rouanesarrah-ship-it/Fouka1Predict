
import os
import io
import json
import joblib
import numpy as np
import pandas as pd

from flask import (
    Flask, render_template_string, request,
    redirect, url_for, session, jsonify, send_file
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-key")

APP_PASSWORD = os.environ.get("APP_PASSWORD", "FOUKA2026")

MODEL_PATH = "fouka1_random_forest.pkl"
METADATA_PATH = "metadata.json"

FEATURES = [
    "Temperature",
    "SDI",
    "Turbidity",
    "Pressure_Drop",
    "Days_since_CIP",
    "Membrane_Age"
]

# --------------------------------------------------
# LOAD MODEL AND METADATA
# --------------------------------------------------

model = None
metadata = {}

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)

    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

except Exception as error:
    print("Model loading error:", error)


# --------------------------------------------------
# SYNTHETIC EDUCATIONAL DATA
# --------------------------------------------------

def generate_demo_data():

    np.random.seed(42)
    n = 500

    data = pd.DataFrame({
        "Temperature": np.random.uniform(15, 32, n),
        "SDI": np.random.uniform(1, 6, n),
        "Turbidity": np.random.uniform(0.1, 2.5, n),
        "Pressure_Drop": np.random.uniform(1, 5, n),
        "Days_since_CIP": np.random.randint(1, 121, n),
        "Membrane_Age": np.random.randint(1, 61, n)
    })

    noise = np.random.normal(0, 4, n)

    data["Fouling_Index"] = (
        3 * data["SDI"]
        + 4 * data["Turbidity"]
        + 0.20 * data["Days_since_CIP"]
        + 0.35 * data["Membrane_Age"]
        + 2 * data["Pressure_Drop"]
        + noise
    )

    data["Fouling_Index"] = data["Fouling_Index"].clip(0, 100)

    return data


demo_data = generate_demo_data()


# --------------------------------------------------
# HTML TEMPLATE
# --------------------------------------------------

TEMPLATE = """
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>FOUKA 1 | Plateforme de prédiction</title>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>

* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    font-family: Arial, sans-serif;
    background: #f3f7fc;
    color: #243447;
}

.layout {
    display: flex;
    min-height: 100vh;
}

.sidebar {
    width: 250px;
    background: #ffffff;
    border-right: 1px solid #e2eaf3;
    padding: 25px 16px;
    position: fixed;
    height: 100vh;
    overflow-y: auto;
}

.logo {
    color: #1769aa;
    font-size: 23px;
    font-weight: bold;
    margin-bottom: 8px;
}

.subtitle {
    font-size: 12px;
    color: #8092a8;
    margin-bottom: 35px;
}

.menu-title {
    font-size: 11px;
    color: #91a0b2;
    margin: 22px 10px 10px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.menu button {
    display: block;
    width: 100%;
    border: none;
    background: transparent;
    text-align: left;
    padding: 13px 12px;
    margin: 4px 0;
    border-radius: 8px;
    color: #53677e;
    font-size: 14px;
    cursor: pointer;
}

.menu button:hover,
.menu button.active {
    background: #eaf4ff;
    color: #1769aa;
    font-weight: bold;
}

.main {
    margin-left: 250px;
    width: calc(100% - 250px);
    padding: 30px;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 28px;
    gap: 15px;
}

.topbar h1 {
    font-size: 25px;
    color: #20364d;
}

.status {
    background: #eaf4ff;
    color: #1769aa;
    padding: 9px 14px;
    border-radius: 20px;
    font-size: 12px;
}

.notice {
    background: #fff8e8;
    border: 1px solid #f1dfb7;
    color: #795d20;
    padding: 13px 16px;
    border-radius: 9px;
    margin-bottom: 22px;
    font-size: 13px;
    line-height: 1.6;
}

.section {
    display: none;
}

.section.active {
    display: block;
}

.cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 17px;
    margin-bottom: 24px;
}

.card {
    background: white;
    border: 1px solid #e5edf5;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(40, 80, 120, 0.04);
}

.card-label {
    color: #8191a5;
    font-size: 13px;
    margin-bottom: 12px;
}

.card-value {
    color: #1769aa;
    font-size: 26px;
    font-weight: bold;
}

.panel {
    background: white;
    border: 1px solid #e5edf5;
    border-radius: 12px;
    padding: 23px;
    margin-bottom: 22px;
}

.panel h2 {
    font-size: 18px;
    margin-bottom: 18px;
    color: #20364d;
}

.panel p {
    color: #60748a;
    line-height: 1.7;
    font-size: 14px;
}

.form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 17px;
}

.field label {
    display: block;
    color: #53677e;
    font-size: 13px;
    margin-bottom: 7px;
}

.field input {
    width: 100%;
    padding: 11px;
    border: 1px solid #d8e3ef;
    border-radius: 7px;
    font-size: 14px;
}

.field input:focus {
    outline: none;
    border-color: #4595d6;
}

.primary-btn {
    border: none;
    background: #247fc1;
    color: white;
    padding: 12px 22px;
    border-radius: 7px;
    cursor: pointer;
    margin-top: 18px;
    font-size: 14px;
}

.primary-btn:hover {
    background: #1769aa;
}

.result {
    margin-top: 18px;
    padding: 17px;
    background: #edf6ff;
    border-radius: 9px;
    color: #195b91;
    line-height: 1.8;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}

th, td {
    padding: 12px;
    text-align: left;
    border-bottom: 1px solid #edf1f6;
}

th {
    color: #1769aa;
    background: #f3f8fd;
}

canvas {
    max-height: 330px;
}

.footer {
    color: #9aa8b7;
    text-align: center;
    font-size: 12px;
    padding: 25px;
}

.login-box {
    max-width: 400px;
    margin: 100px auto;
    background: white;
    padding: 35px;
    border-radius: 13px;
    box-shadow: 0 5px 25px rgba(0,0,0,0.07);
}

.login-box input {
    width: 100%;
    padding: 12px;
    margin-top: 15px;
    border: 1px solid #d8e3ef;
    border-radius: 7px;
}

.error {
    color: #c0392b;
    margin-top: 12px;
    font-size: 13px;
}

@media(max-width: 800px) {
    .sidebar {
        width: 190px;
    }

    .main {
        margin-left: 190px;
        width: calc(100% - 190px);
        padding: 18px;
    }
}

@media(max-width: 600px) {
    .layout {
        display: block;
    }

    .sidebar {
        position: relative;
        width: 100%;
        height: auto;
    }

    .main {
        margin-left: 0;
        width: 100%;
    }
}

</style>
</head>

<body>

{% if not logged_in %}

<div class="login-box">
    <h1 style="color:#1769aa;">FOUKA 1</h1>
    <p style="margin-top:10px;color:#8092a8;">
        Plateforme expérimentale de prédiction
    </p>

    <form method="POST" action="/login">
        <input type="password" name="password"
               placeholder="Mot de passe" required>
        <button class="primary-btn" style="width:100%;">
            Se connecter
        </button>
    </form>

    {% if error %}
    <div class="error">{{ error }}</div>
    {% endif %}
</div>

{% else %}

<div class="layout">

<aside class="sidebar">

    <div class="logo">FOUKA 1</div>
    <div class="subtitle">Système de prédiction par IA</div>

    <div class="menu">

        <div class="menu-title">Navigation principale</div>

        <button class="active" onclick="showSection('dashboard', this)">
            Tableau de bord
        </button>

        <button onclick="showSection('hydraulics', this)">
            Calculs hydrauliques
        </button>

        <button onclick="showSection('membrane', this)">
            Performance des membranes
        </button>

        <button onclick="showSection('simulation', this)">
            Simulation du colmatage
        </button>

        <div class="menu-title">Intelligence artificielle</div>

        <button onclick="showSection('prediction', this)">
            Prédiction Random Forest
        </button>

        <button onclick="showSection('importance', this)">
            Importance des variables
        </button>

        <button onclick="showSection('dataset', this)">
            Base de données
        </button>

        <button onclick="showSection('about', this)">
            À propos du projet
        </button>

        <div class="menu-title">Compte</div>

        <button onclick="window.location.href='/logout'">
            Déconnexion
        </button>

    </div>

</aside>


<main class="main">

<div class="topbar">
    <h1>Plateforme de prédiction</h1>
    <span class="status">Prototype expérimental</span>
</div>

<div class="notice">
    <strong>Attention :</strong>
    Cette version utilise des données synthétiques à des fins
    pédagogiques. Les résultats ne constituent pas une validation
    industrielle pour la station de dessalement Fouka 1.
</div>


<!-- DASHBOARD -->

<section id="dashboard" class="section active">

    <div class="cards">

        <div class="card">
            <div class="card-label">Algorithme utilisé</div>
            <div class="card-value" style="font-size:20px;">
                Random Forest
            </div>
        </div>

        <div class="card">
            <div class="card-label">Nombre d'observations</div>
            <div class="card-value">500</div>
        </div>

        <div class="card">
            <div class="card-label">Nombre de variables</div>
            <div class="card-value">6</div>
        </div>

        <div class="card">
            <div class="card-label">Coefficient R²</div>
            <div class="card-value">{{ metrics.get('R2', 'N/D') }}</div>
        </div>

    </div>

    <div class="panel">
        <h2>Présentation du système</h2>
        <p>
            Cette plateforme a été développée dans le cadre d'un projet
            de recherche portant sur l'application des méthodes
            d'intelligence artificielle à la prédiction des performances
            d'une station de dessalement par osmose inverse.
        </p>
        <br>
        <p>
            L'objectif expérimental est d'étudier l'influence de
            plusieurs paramètres opérationnels sur un indice pédagogique
            de colmatage des membranes.
        </p>
    </div>

    <div class="panel">
        <h2>Évaluation du modèle</h2>

        <div class="cards">

            <div class="card">
                <div class="card-label">R²</div>
                <div class="card-value">{{ metrics.get('R2', 'N/D') }}</div>
            </div>

            <div class="card">
                <div class="card-label">MAE</div>
                <div class="card-value">{{ metrics.get('MAE', 'N/D') }}</div>
            </div>

            <div class="card">
                <div class="card-label">RMSE</div>
                <div class="card-value">{{ metrics.get('RMSE', 'N/D') }}</div>
            </div>

        </div>

        <p>
            Ces métriques proviennent de l'évaluation réalisée dans
            Google Colab sur un jeu de données synthétiques.
            Elles ne représentent pas une validation sur des données
            réelles de Fouka 1.
        </p>
    </div>

</section>


<!-- HYDRAULICS -->

<section id="hydraulics" class="section">

    <div class="panel">
        <h2>Calculs hydrauliques</h2>

        <p>
            Calcul du taux de récupération et de la perte de pression
            à partir des paramètres hydrauliques.
        </p>

        <form method="POST" action="/calculate/hydraulics">

            <div class="form-grid">

                <div class="field">
                    <label>Débit d'alimentation Qf (m³/h)</label>
                    <input type="number" step="any" name="qf"
                           value="1000" required>
                </div>

                <div class="field">
                    <label>Débit de perméat Qp (m³/h)</label>
                    <input type="number" step="any" name="qp"
                           value="450" required>
                </div>

                <div class="field">
                    <label>Pression d'entrée (bar)</label>
                    <input type="number" step="any" name="pf"
                           value="60" required>
                </div>

                <div class="field">
                    <label>Pression de sortie concentrat (bar)</label>
                    <input type="number" step="any" name="pc"
                           value="57" required>
                </div>

            </div>

            <button class="primary-btn">Effectuer le calcul</button>

        </form>

        {% if hydraulic_result %}
        <div class="result">
            <strong>Résultats :</strong><br>
            Débit de concentrat : {{ hydraulic_result.qc }} m³/h<br>
            Taux de récupération : {{ hydraulic_result.recovery }} %<br>
            Différence de pression ΔP : {{ hydraulic_result.dp }} bar
        </div>
        {% endif %}

        {% if hydraulic_error %}
        <div class="result">{{ hydraulic_error }}</div>
        {% endif %}

    </div>

</section>


<!-- MEMBRANE -->

<section id="membrane" class="section">

    <div class="panel">

        <h2>Performance des membranes</h2>

        <p>
            Calcul du flux de perméat, de la perméabilité hydraulique
            apparente et du rejet apparent basé sur les valeurs de TDS.
        </p>

        <form method="POST" action="/calculate/membrane">

            <div class="form-grid">

                <div class="field">
                    <label>Débit de perméat (m³/h)</label>
                    <input type="number" step="any" name="permeate"
                           value="450" required>
                </div>

                <div class="field">
                    <label>Surface membranaire (m²)</label>
                    <input type="number" step="any" name="area"
                           value="40000" required>
                </div>

                <div class="field">
                    <label>NDP supposée (bar)</label>
                    <input type="number" step="any" name="ndp"
                           value="15" required>
                </div>

                <div class="field">
                    <label>TDS alimentation (mg/L)</label>
                    <input type="number" step="any" name="tdsf"
                           value="35000" required>
                </div>

                <div class="field">
                    <label>TDS perméat (mg/L)</label>
                    <input type="number" step="any" name="tdsp"
                           value="200" required>
                </div>

            </div>

            <button class="primary-btn">Calculer les performances</button>

        </form>

        {% if membrane_result %}
        <div class="result">
            <strong>Résultats :</strong><br>
            Flux : {{ membrane_result.flux }} L/m²/h<br>
            Perméabilité hydraulique apparente :
            {{ membrane_result.permeability }} L/m²/h/bar<br>
            Rejet apparent basé sur le TDS :
            {{ membrane_result.rejection }} %
            <br><br>
            <small>
            La NDP est une valeur saisie et supposée.
            La perméabilité obtenue n'est pas normalisée.
            Le TDS est utilisé ici comme approximation de la concentration.
            </small>
        </div>
        {% endif %}

        {% if membrane_error %}
        <div class="result">{{ membrane_error }}</div>
        {% endif %}

    </div>

</section>


<!-- SIMULATION -->

<section id="simulation" class="section">

    <div class="panel">
        <h2>Simulation illustrative du colmatage</h2>

        <p>
            Cette courbe représente une relation illustrative entre
            un indice de colmatage simulé et la perméabilité.
            Elle ne constitue pas une relation expérimentale mesurée
            à Fouka 1.
        </p>

        <canvas id="simulationChart"></canvas>
    </div>

    <div class="panel">
        <h2>Interprétation</h2>
        <p>
            Dans cette simulation, l'augmentation de l'indice de
            colmatage s'accompagne d'une diminution de la perméabilité.
            Cette représentation permet d'illustrer l'effet possible
            du colmatage sur les performances hydrauliques d'une membrane.
        </p>
    </div>

</section>


<!-- PREDICTION -->

<section id="prediction" class="section">

    <div class="panel">

        <h2>Prédiction par Random Forest</h2>

        <p>
            Saisissez les paramètres d'entrée pour obtenir une
            prédiction de l'indice synthétique de colmatage.
        </p>

        {% if not model_loaded %}
        <div class="result">
            Le modèle n'a pas pu être chargé.
            Vérifiez la présence du fichier
            fouka1_random_forest.pkl.
        </div>
        {% else %}

        <form method="POST" action="/predict">

            <div class="form-grid">

                <div class="field">
                    <label>Température (°C)</label>
                    <input type="number" step="any" name="Temperature"
                           value="25" required>
                </div>

                <div class="field">
                    <label>SDI</label>
                    <input type="number" step="any" name="SDI"
                           value="4" required>
                </div>

                <div class="field">
                    <label>Turbidité (NTU)</label>
                    <input type="number" step="any" name="Turbidity"
                           value="1.5" required>
                </div>

                <div class="field">
                    <label>Différence de pression (bar)</label>
                    <input type="number" step="any" name="Pressure_Drop"
                           value="3.5" required>
                </div>

                <div class="field">
                    <label>Jours depuis le dernier CIP</label>
                    <input type="number" name="Days_since_CIP"
                           value="60" required>
                </div>

                <div class="field">
                    <label>Âge de la membrane (mois)</label>
                    <input type="number" name="Membrane_Age"
                           value="30" required>
                </div>

            </div>

            <button class="primary-btn">Lancer la prédiction</button>

        </form>

        {% endif %}

        {% if prediction_result is not none %}
        <div class="result">
            <strong>Résultat de la prédiction :</strong><br>
            Indice synthétique de colmatage :
            <strong>{{ prediction_result }}</strong>
            <br><br>
            <small>
            Cette valeur est un indice issu du modèle entraîné
            sur des données synthétiques. Elle ne doit pas être
            interprétée comme un pourcentage réel de colmatage.
            </small>
        </div>
        {% endif %}

        {% if prediction_error %}
        <div class="result">{{ prediction_error }}</div>
        {% endif %}

    </div>

</section>


<!-- FEATURE IMPORTANCE -->

<section id="importance" class="section">

    <div class="panel">
        <h2>Importance des variables</h2>

        <p>
            Importance calculée à partir du modèle Random Forest chargé.
            Elle indique la contribution des variables aux prédictions
            du modèle, et non une relation de causalité.
        </p>

        {% if importances %}
        <canvas id="importanceChart"></canvas>

        <table>
            <thead>
                <tr>
                    <th>Variable</th>
                    <th>Importance</th>
                </tr>
            </thead>
            <tbody>
                {% for item in importances %}
                <tr>
                    <td>{{ item.name }}</td>
                    <td>{{ item.value }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% else %}
        <p>Les importances ne sont pas disponibles.</p>
        {% endif %}

    </div>

</section>


<!-- DATASET -->

<section id="dataset" class="section">

    <div class="panel">

        <h2>Base de données expérimentale simulée</h2>

        <p>
            Aperçu des premières observations du jeu de données
            synthétique utilisé pour l'apprentissage.
        </p>

        <br>

        <a href="/download">
            <button class="primary-btn">Télécharger le fichier CSV</button>
        </a>

        <br><br>

        <div style="overflow-x:auto;">
            {{ dataset_html | safe }}
        </div>

    </div>

</section>


<!-- ABOUT -->

<section id="about" class="section">

    <div class="panel">

        <h2>À propos du projet</h2>

        <p>
            <strong>Titre :</strong><br>
            Application des méthodes d'intelligence artificielle
            pour la prédiction des performances d'une station
            de dessalement : focus sur le colmatage des membranes,
            cas de Fouka 1.
        </p>

        <br>

        <p>
            <strong>Méthode d'apprentissage :</strong>
            Random Forest Regressor.
        </p>

        <br>

        <p>
            <strong>Variables d'entrée :</strong>
            Température, SDI, turbidité, différence de pression,
            jours depuis le dernier nettoyage CIP et âge de la membrane.
        </p>

        <br>

        <p>
            <strong>Variable cible :</strong>
            Fouling_Index, indice synthétique de colmatage.
        </p>

        <br>

        <p>
            <strong>Nature des données :</strong>
            données synthétiques à visée pédagogique.
        </p>

        <br>

        <p>
            <strong>Limite :</strong>
            Une validation sur des données historiques réelles
            de la station est nécessaire avant toute utilisation
            opérationnelle.
        </p>

    </div>

</section>


<div class="footer">
    FOUKA 1 — Prototype expérimental de recherche
    <br>
    Intelligence artificielle et dessalement par osmose inverse
</div>

</main>
</div>


<script>

function showSection(id, button) {

    document.querySelectorAll(".section").forEach(section => {
        section.classList.remove("active");
    });

    document.getElementById(id).classList.add("active");

    document.querySelectorAll(".menu button").forEach(btn => {
        btn.classList.remove("active");
    });

    button.classList.add("active");
}


new Chart(document.getElementById("simulationChart"), {
    type: "line",
    data: {
        labels: [0, 10, 20, 30, 40, 50, 60],
        datasets: [{
            label: "Perméabilité illustrative",
            data: [0.75, 0.71, 0.66, 0.60, 0.54, 0.47, 0.39],
            borderWidth: 3,
            tension: 0.25
        }]
    },
    options: {
        responsive: true,
        plugins: {
            legend: { display: true }
        },
        scales: {
            x: {
                title: {
                    display: true,
                    text: "Indice de colmatage simulé (%)"
                }
            },
            y: {
                title: {
                    display: true,
                    text: "Perméabilité illustrative"
                }
            }
        }
    }
});


{% if importances %}

new Chart(document.getElementById("importanceChart"), {
    type: "bar",
    data: {
        labels: {{ importance_labels | tojson }},
        datasets: [{
            label: "Importance des variables",
            data: {{ importance_values | tojson }},
            borderWidth: 1
        }]
    },
    options: {
        indexAxis: "y",
        responsive: true
    }
});

{% endif %}

</script>

{% endif %}

</body>
</html>
"""


# --------------------------------------------------
# DASHBOARD RENDERING
# --------------------------------------------------

def render_dashboard(
    hydraulic_result=None,
    hydraulic_error=None,
    membrane_result=None,
    membrane_error=None,
    prediction_result=None,
    prediction_error=None
):

    metrics = metadata.get("metrics", {})

    importances = []

    if model is not None and hasattr(model, "feature_importances_"):

        values = model.feature_importances_

        importances = [
            {
                "name": name,
                "value": round(float(value), 4)
            }
            for name, value in zip(FEATURES, values)
        ]

        importances.sort(
            key=lambda x: x["value"],
            reverse=True
        )

    dataset_html = demo_data.head(10).round(3).to_html(
        index=False,
        classes="table",
        border=0
    )

    return render_template_string(
        TEMPLATE,
        logged_in=True,
        error=None,
        metrics=metrics,
        model_loaded=model is not None,
        importances=importances,
        importance_labels=[x["name"] for x in importances],
        importance_values=[x["value"] for x in importances],
        dataset_html=dataset_html,
        hydraulic_result=hydraulic_result,
        hydraulic_error=hydraulic_error,
        membrane_result=membrane_result,
        membrane_error=membrane_error,
        prediction_result=prediction_result,
        prediction_error=prediction_error
    )


# --------------------------------------------------
# LOGIN AND HOME
# --------------------------------------------------

@app.route("/")
def home():
    return redirect(url_for("dashboard"))


@app.route("/login", methods=["POST"])
def login():

    password = request.form.get("password", "")

    if password == APP_PASSWORD:
        session["logged_in"] = True
        return redirect(url_for("dashboard"))

    return render_template_string(
        TEMPLATE,
        logged_in=False,
        error="Mot de passe incorrect."
    )


@app.route("/app")
def dashboard():

    if not session.get("logged_in"):
        return render_template_string(
            TEMPLATE,
            logged_in=False,
            error=None
        )

    return render_dashboard()


@app.route("/logout")
def logout():

    session.clear()
    return redirect(url_for("dashboard"))


# --------------------------------------------------
# HYDRAULIC CALCULATIONS
# --------------------------------------------------

@app.route("/calculate/hydraulics", methods=["POST"])
def calculate_hydraulics():

    if not session.get("logged_in"):
        return redirect(url_for("dashboard"))

    try:

        qf = float(request.form["qf"])
        qp = float(request.form["qp"])
        pf = float(request.form["pf"])
        pc = float(request.form["pc"])

        if qf <= 0:
            raise ValueError("Le débit d'alimentation doit être positif.")

        if qp < 0 or qp > qf:
            raise ValueError("Le débit de perméat doit être compris entre 0 et Qf.")

        qc = qf - qp
        recovery = (qp / qf) * 100
        dp = pf - pc

        result = {
            "qc": round(qc, 2),
            "recovery": round(recovery, 2),
            "dp": round(dp, 2)
        }

        return render_dashboard(hydraulic_result=result)

    except Exception as error:

        return render_dashboard(
            hydraulic_error="Erreur de calcul : " + str(error)
        )


# --------------------------------------------------
# MEMBRANE CALCULATIONS
# --------------------------------------------------

@app.route("/calculate/membrane", methods=["POST"])
def calculate_membrane():

    if not session.get("logged_in"):
        return redirect(url_for("dashboard"))

    try:

        permeate = float(request.form["permeate"])
        area = float(request.form["area"])
        ndp = float(request.form["ndp"])
        tdsf = float(request.form["tdsf"])
        tdsp = float(request.form["tdsp"])

        if permeate < 0 or area <= 0 or ndp <= 0:
            raise ValueError("Vérifiez les valeurs du débit, de la surface et de la NDP.")

        if tdsf <= 0 or tdsp < 0 or tdsp > tdsf:
            raise ValueError("Vérifiez les concentrations TDS.")

        flux = (permeate * 1000) / area
        permeability = flux / ndp
        rejection = (1 - tdsp / tdsf) * 100

        result = {
            "flux": round(flux, 3),
            "permeability": round(permeability, 3),
            "rejection": round(rejection, 3)
        }

        return render_dashboard(membrane_result=result)

    except Exception as error:

        return render_dashboard(
            membrane_error="Erreur de calcul : " + str(error)
        )


# --------------------------------------------------
# RANDOM FOREST PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if not session.get("logged_in"):
        return redirect(url_for("dashboard"))

    if model is None:
        return render_dashboard(
            prediction_error="Le modèle Random Forest est indisponible."
        )

    try:

        values = {}

        for feature in FEATURES:
            values[feature] = float(request.form[feature])

        if values["Days_since_CIP"] < 0 or values["Membrane_Age"] < 0:
            raise ValueError("Les durées ne peuvent pas être négatives.")

        if values["SDI"] < 0 or values["Turbidity"] < 0:
            raise ValueError("SDI et turbidité doivent être positifs ou nuls.")

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        prediction = float(model.predict(input_data)[0])

        prediction = round(prediction, 2)

        history = session.get("history", [])

        history.insert(0, {
            "prediction": prediction,
            "values": values
        })

        session["history"] = history[:5]

        return render_dashboard(
            prediction_result=prediction
        )

    except Exception as error:

        return render_dashboard(
            prediction_error="Erreur de prédiction : " + str(error)
        )


# --------------------------------------------------
# CSV DOWNLOAD
# --------------------------------------------------

@app.route("/download")
def download():

    if not session.get("logged_in"):
        return redirect(url_for("dashboard"))

    output = io.BytesIO()

    csv_data = demo_data.to_csv(
        index=False,
        sep=";",
        decimal=","
    )

    output.write(csv_data.encode("utf-8-sig"))
    output.seek(0)

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name="FOUKA1_donnees_synthetiques.csv"
    )


# --------------------------------------------------
# API
# --------------------------------------------------

@app.route("/api/health")
def api_health():

    return jsonify({
        "status": "online",
        "project": "FOUKA 1",
        "model_loaded": model is not None,
        "data_type": "Synthetic educational data"
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():

    if model is None:
        return jsonify({
            "error": "Model not available"
        }), 503

    try:

        values = request.get_json(force=True)

        input_data = pd.DataFrame(
            [[float(values[name]) for name in FEATURES]],
            columns=FEATURES
        )

        prediction = float(model.predict(input_data)[0])

        return jsonify({
            "Fouling_Index": round(prediction, 2),
            "unit": "Synthetic index, not a real fouling percentage",
            "data_type": "Synthetic educational data"
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
