from flask import Flask, render_template, request, redirect, url_for, session
from pathlib import Path
import os
import math
import sqlite3
import markdown
from google import genai
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key")

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "database" / "salud.db"
ENV_PATH = BASE_DIR / ".env"

def get_database_connection() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)

def initialize_database() -> None:
    with get_database_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS pacientes(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT,
                edad INTEGER,
                ciudad TEXT,
                enfermedad TEXT,
                sintomas TEXT,
                fecha TEXT,
                genero TEXT DEFAULT 'No especificado'
            )
            """
        )
        # Agregar columna genero si no existe
        try:
            connection.execute("ALTER TABLE pacientes ADD COLUMN genero TEXT DEFAULT 'No especificado'")
        except sqlite3.OperationalError:
            pass  # La columna ya existe

def render_login_page(error_message: str | None = None):
    return render_template("login.html", error=error_message)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY. Add it to the .env file.")

client = genai.Client(api_key=api_key)
initialize_database()


# ── Hypothesis testing helpers ──────────────────────────────────────────────

def _z_critical(alpha: float, tail: str) -> float:
    """Return the critical z value for a given alpha and tail type."""
    table = {
        0.01:  {"right": 2.326, "left": 2.326, "two": 2.576},
        0.05:  {"right": 1.645, "left": 1.645, "two": 1.960},
        0.10:  {"right": 1.282, "left": 1.282, "two": 1.645},
    }
    return table.get(alpha, {}).get(tail, 1.960)


def _decide(z_calc: float, z_crit: float, tail: str) -> tuple[bool, str]:
    """Return (reject_h0, explanation string)."""
    if tail == "right":
        reject = z_calc > z_crit
        rule = f"Z calculado ({z_calc:.4f}) {'>' if reject else '≤'} Z crítico ({z_crit})"
    elif tail == "left":
        reject = z_calc < -z_crit
        rule = f"Z calculado ({z_calc:.4f}) {'<' if reject else '≥'} −Z crítico (−{z_crit})"
    else:  # two-tailed
        reject = abs(z_calc) > z_crit
        rule = f"|Z calculado| ({abs(z_calc):.4f}) {'>' if reject else '≤'} Z crítico ({z_crit})"
    return reject, rule


def _make_hypothesis_math(test_kind: str, tail: str, params: dict) -> str:
    """Return a LaTeX block with H0/H1 for the given test kind and tail.
    test_kind: 'one_prop','one_mean','two_prop','two_mean'
    params: extra values like p0 or mu0 when needed.
    """
    if test_kind == 'one_prop':
        p0 = params.get('p0')
        p0_str = f"{p0:.2f}"
        if tail == 'left':
            h0 = f"p \\ge {p0_str}"
            h1 = f"p \\lt {p0_str}"
        elif tail == 'right':
            h0 = f"p \\le {p0_str}"
            h1 = f"p \\gt {p0_str}"
        else:
            h0 = f"p = {p0_str}"
            h1 = f"p \\neq {p0_str}"

    elif test_kind == 'one_mean':
        mu0 = params.get('mu0')
        mu0_str = f"{mu0:.1f}"
        if tail == 'left':
            h0 = f"\\mu \\ge {mu0_str}"
            h1 = f"\\mu \\lt {mu0_str}"
        elif tail == 'right':
            h0 = f"\\mu \\le {mu0_str}"
            h1 = f"\\mu \\gt {mu0_str}"
        else:
            h0 = f"\\mu = {mu0_str}"
            h1 = f"\\mu \\neq {mu0_str}"

    elif test_kind == 'two_prop':
        if tail == 'left':
            h0 = "p_1 \\ge p_2"
            h1 = "p_1 \\lt p_2"
        elif tail == 'right':
            h0 = "p_1 \\le p_2"
            h1 = "p_1 \\gt p_2"
        else:
            h0 = "p_1 = p_2"
            h1 = "p_1 \\neq p_2"

    elif test_kind == 'two_mean':
        if tail == 'left':
            h0 = "\\mu_1 \\ge \\mu_2"
            h1 = "\\mu_1 \\lt \\mu_2"
        elif tail == 'right':
            h0 = "\\mu_1 \\le \\mu_2"
            h1 = "\\mu_1 \\gt \\mu_2"
        else:
            h0 = "\\mu_1 = \\mu_2"
            h1 = "\\mu_1 \\neq \\mu_2"

    else:
        h0 = "---"
        h1 = "---"

    # Build aligned LaTeX block
    return r"$$\begin{aligned} H_0 &:\; " + h0 + r"\\\
            H_1 &:\; " + h1 + r"\end{aligned}$$"


def run_proportion_one(data: dict) -> dict:
    """
    One-population proportion test.
    H0: p = p0   H1: p > / < / ≠ p0
    """
    disease   = data["disease"]
    p0        = float(data["p0"]) / 100          # entered as percentage
    tail      = data["tail"]                      # right | left | two
    alpha     = float(data["alpha"])
    keyword   = data.get("keyword", "").strip()   # optional symptom keyword

    with get_database_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM pacientes")
        n = cur.fetchone()[0]

        if keyword:
            cur.execute(
                "SELECT COUNT(*) FROM pacientes WHERE enfermedad=? AND sintomas LIKE ?",
                (disease, f"%{keyword}%"),
            )
        else:
            cur.execute(
                "SELECT COUNT(*) FROM pacientes WHERE enfermedad=?", (disease,)
            )
        x = cur.fetchone()[0]

        cur.execute("SELECT nombre, edad, ciudad, enfermedad, sintomas FROM pacientes")
        sample_rows = cur.fetchall()

    if n == 0:
        return {"error": "No hay pacientes registrados en la base de datos."}

    p_hat = x / n
    se    = math.sqrt(p0 * (1 - p0) / n)

    if se == 0:
        return {"error": "Error de cálculo: desviación estándar es cero (p₀ = 0 o 1)."}

    z_calc = (p_hat - p0) / se
    z_crit = _z_critical(alpha, tail)
    reject, rule = _decide(z_calc, z_crit, tail)
 
    # Build H0 / H1 strings
    tail_symbols = {"right": ">", "left": "<", "two": "≠"}
    h1_symbol = tail_symbols[tail]

    label = f"pacientes con {disease}" + (f" y síntoma '{keyword}'" if keyword else "")

    return {
        "test_type":   "Prueba Z — Proporciones (1 población)",
        "h0":          f"p = {p0:.2f}",
        "h1":          f"p {h1_symbol} {p0:.2f}",
        "alpha":       alpha,
        "tail":        tail,
        "n":           n,
        "x":           x,
        "p_hat":       round(p_hat, 4),
        "p0":          p0,
        "se":          round(se, 4),
        "z_calc":      round(z_calc, 4),
        "z_crit":      z_crit,
        "reject":      reject,
        "rule":        rule,
        "label":       label,
        "formula":     r"$$Z = \frac{\hat{p} - p_0}{\sqrt{p_0(1 - p_0)/n}}$$",
        "h_math":      _make_hypothesis_math('one_prop', tail, {'p0': p0}),
        "sample_rows": sample_rows,
        "conclusion":  _conclusion_proportion(reject, disease, p_hat, p0, h1_symbol, keyword),
    }


def run_mean_one(data: dict) -> dict:
    """
    One-population mean test on patient age.
    H0: μ = μ0   H1: μ > / < / ≠ μ0
    """
    mu0   = float(data["mu0"])
    tail  = data["tail"]
    alpha = float(data["alpha"])

    with get_database_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT edad FROM pacientes WHERE edad IS NOT NULL")
        ages = [row[0] for row in cur.fetchall()]
        cur.execute("SELECT nombre, edad, ciudad, enfermedad FROM pacientes")
        sample_rows = cur.fetchall()

    n = len(ages)
    if n < 2:
        return {"error": "Se necesitan al menos 2 pacientes con edad registrada."}

    mean  = sum(ages) / n
    s     = math.sqrt(sum((a - mean) ** 2 for a in ages) / (n - 1))
    se    = s / math.sqrt(n)
    z_calc = (mean - mu0) / se
    z_crit = _z_critical(alpha, tail)
    reject, rule = _decide(z_calc, z_crit, tail)

    tail_symbols = {"right": ">", "left": "<", "two": "≠"}
    h1_symbol = tail_symbols[tail]

    return {
        "test_type":   "Prueba Z — Media poblacional (edad)",
        "h0":          f"μ = {mu0:.1f}",
        "h1":          f"μ {h1_symbol} {mu0:.1f}",
        "alpha":       alpha,
        "tail":        tail,
        "n":           n,
        "mean":        round(mean, 4),
        "mu0":         mu0,
        "s":           round(s, 4),
        "se":          round(se, 4),
        "z_calc":      round(z_calc, 4),
        "z_crit":      z_crit,
        "reject":      reject,
        "rule":        rule,
        "ages":        ages,
        "formula":     r"$$Z = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}$$",
        "h_math":      _make_hypothesis_math('one_mean', tail, {'mu0': mu0}),
        "sample_rows": sample_rows,
        "conclusion":  _conclusion_mean(reject, mean, mu0, h1_symbol),
    }


def run_proportion_two(data: dict) -> dict:
    """
    Two-population proportion test.
    H0: p1 = p2   H1: p1 > / < / ≠ p2
    """
    disease1 = data["disease1"]
    disease2 = data["disease2"]
    keyword  = data.get("keyword", "").strip()
    tail     = data["tail"]
    alpha    = float(data["alpha"])

    with get_database_connection() as conn:
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM pacientes WHERE enfermedad=?", (disease1,))
        n1 = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM pacientes WHERE enfermedad=?", (disease2,))
        n2 = cur.fetchone()[0]

        if not keyword:
            return {
                "error": (
                    "Para comparar dos proporciones entre enfermedades, ingresa un síntoma "
                    "o palabra clave que se use en ambos grupos."
                )
            }

        cur.execute(
            "SELECT COUNT(*) FROM pacientes WHERE enfermedad=? AND sintomas LIKE ?",
            (disease1, f"%{keyword}%"),
        )
        x1 = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM pacientes WHERE enfermedad=? AND sintomas LIKE ?",
            (disease2, f"%{keyword}%"),
        )
        x2 = cur.fetchone()[0]

        cur.execute(
            "SELECT nombre, edad, ciudad, enfermedad, sintomas FROM pacientes WHERE enfermedad IN (?, ?)",
            (disease1, disease2),
        )
        sample_rows = cur.fetchall()

    if n1 == 0 or n2 == 0:
        return {"error": f"Una de las enfermedades no tiene pacientes registrados."}

    p1 = x1 / n1
    p2 = x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se     = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))

    if se == 0:
        return {"error": "Error de cálculo: no hay variabilidad suficiente entre los grupos."}

    z_calc = (p1 - p2) / se
    z_crit = _z_critical(alpha, tail)
    reject, rule = _decide(z_calc, z_crit, tail)

    tail_symbols = {"right": ">", "left": "<", "two": "≠"}
    h1_symbol = tail_symbols[tail]
    label = f"síntoma '{keyword}'" if keyword else "proporción de casos"

    return {
        "test_type":   "Prueba Z — Comparación de 2 proporciones",
        "h0":          "p₁ = p₂",
        "h1":          f"p₁ {h1_symbol} p₂",
        "alpha":       alpha,
        "tail":        tail,
        "disease1":    disease1,
        "disease2":    disease2,
        "n1":          n1, "n2": n2,
        "x1":          x1, "x2": x2,
        "p1":          round(p1, 4),
        "p2":          round(p2, 4),
        "p_pool":      round(p_pool, 4),
        "se":          round(se, 4),
        "z_calc":      round(z_calc, 4),
        "z_crit":      z_crit,
        "reject":      reject,
        "rule":        rule,
        "label":       label,
        "formula":     r"$$Z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}_c (1 - \hat{p}_c) (1/n_1 + 1/n_2)}}$$",
        "h_math":      _make_hypothesis_math('two_prop', tail, {}),
        "sample_rows": sample_rows,
        "conclusion":  _conclusion_two_prop(reject, disease1, disease2, p1, p2, h1_symbol, keyword),
    }


def run_gender_global_proportion(data: dict) -> dict:
    """
    Global comparison of patient counts by gender.
    H0: p_masculino = 0.5
    H1: p_masculino ≠ 0.5
    """
    alpha = float(data.get('alpha', '0.05'))
    tail = 'two'

    with get_database_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM pacientes WHERE genero='Masculino'")
        n1 = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM pacientes WHERE genero='Femenino'")
        n2 = cur.fetchone()[0]
        cur.execute(
            "SELECT nombre, edad, ciudad, enfermedad, sintomas, genero FROM pacientes "
            "WHERE genero IN ('Masculino','Femenino')",
        )
        sample_rows = cur.fetchall()

    n = n1 + n2
    if n == 0 or n1 == 0 or n2 == 0:
        return {"error": "Se necesitan pacientes registrados para ambos géneros (Masculino y Femenino)."}

    p1 = n1 / n
    p2 = n2 / n
    p0 = 0.5
    se = math.sqrt(p0 * (1 - p0) / n)

    if se == 0:
        return {"error": "Error de cálculo: no hay variabilidad suficiente para la comparación global de géneros."}

    z_calc = (p1 - p0) / se
    z_crit = _z_critical(alpha, tail)
    reject, rule = _decide(z_calc, z_crit, tail)
    higher_gender = 'Masculino' if p1 > p0 else 'Femenino' if p1 < p0 else 'Ambos géneros tienen la misma proporción'

    return {
        "test_type":   "Prueba Z — Género global",
        "h0":          "p = 0.5",
        "h1":          "p ≠ 0.5",
        "alpha":       alpha,
        "tail":        tail,
        "n":           n,
        "n1":          n1,
        "n2":          n2,
        "p1":          round(p1, 4),
        "p2":          round(p2, 4),
        "p0":          p0,
        "se":          round(se, 4),
        "z_calc":      round(z_calc, 4),
        "z_crit":      z_crit,
        "reject":      reject,
        "rule":        rule,
        "label":       "Proporción global de pacientes masculinos vs femeninos",
        "formula":     r"$$Z = \frac{\hat{p} - p_0}{\sqrt{p_0(1 - p_0)/n}}$$",
        "h_math":      _make_hypothesis_math('one_prop', tail, {'p0': p0}),
        "sample_rows": sample_rows,
        "higher_gender": higher_gender,
        "conclusion":  _conclusion_gender_vs_disease_global(reject, p1, p2, higher_gender),
    }


def run_mean_two(data: dict) -> dict:
    """
    Two-population mean test on age.
    H0: μ1 = μ2   H1: μ1 > / < / ≠ μ2
    """
    disease1 = data.get("disease1_mean", "").strip()
    disease2 = data.get("disease2_mean", "").strip()
    tail     = data["tail"]
    alpha    = float(data["alpha"])

    if not disease1 or not disease2:
        return {"error": "Selecciona ambas enfermedades para comparar edades."}
    if disease1 == disease2:
        return {"error": "Selecciona dos enfermedades diferentes para comparar."}

    with get_database_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT edad FROM pacientes WHERE enfermedad=? AND edad IS NOT NULL", (disease1,))
        ages1 = [r[0] for r in cur.fetchall()]
        cur.execute("SELECT edad FROM pacientes WHERE enfermedad=? AND edad IS NOT NULL", (disease2,))
        ages2 = [r[0] for r in cur.fetchall()]
        cur.execute(
            "SELECT nombre, edad, ciudad, enfermedad FROM pacientes WHERE enfermedad IN (?, ?)",
            (disease1, disease2),
        )
        sample_rows = cur.fetchall()

    if len(ages1) < 2 or len(ages2) < 2:
        return {"error": "Cada enfermedad necesita al menos 2 pacientes con edad registrada."}

    def stats(lst):
        n = len(lst)
        m = sum(lst) / n
        s = math.sqrt(sum((v - m) ** 2 for v in lst) / (n - 1))
        return n, m, s

    n1, m1, s1 = stats(ages1)
    n2, m2, s2 = stats(ages2)

    se     = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    z_calc = (m1 - m2) / se
    z_crit = _z_critical(alpha, tail)
    reject, rule = _decide(z_calc, z_crit, tail)

    tail_symbols = {"right": ">", "left": "<", "two": "≠"}
    h1_symbol = tail_symbols[tail]

    return {
        "test_type":   "Prueba Z — Comparación de 2 medias (edad)",
        "h0":          "μ₁ = μ₂",
        "h1":          f"μ₁ {h1_symbol} μ₂",
        "alpha":       alpha,
        "tail":        tail,
        "disease1":    disease1,
        "disease2":    disease2,
        "n1":          n1, "n2": n2,
        "mean1":       round(m1, 4),
        "mean2":       round(m2, 4),
        "s1":          round(s1, 4),
        "s2":          round(s2, 4),
        "se":          round(se, 4),
        "z_calc":      round(z_calc, 4),
        "z_crit":      z_crit,
        "reject":      reject,
        "rule":        rule,
        "ages1":       ages1,
        "ages2":       ages2,
        "formula":     r"$$Z = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}$$",
        "h_math":      _make_hypothesis_math('two_mean', tail, {}),
        "sample_rows": sample_rows,
        "conclusion":  _conclusion_two_mean(reject, disease1, disease2, m1, m2, h1_symbol),
    }


# ── Auto-conclusion helpers ──────────────────────────────────────────────────

def _conclusion_proportion(reject, disease, p_hat, p0, symbol, keyword):
    pct = f"{p_hat * 100:.1f}%"
    p0_pct = f"{p0 * 100:.1f}%"
    kw = f" con síntoma '{keyword}'" if keyword else ""
    if reject:
        return (
            f"Con los datos analizados se rechaza H₀. La proporción observada de pacientes "
            f"con {disease}{kw} es {pct}, lo que proporciona evidencia estadística suficiente "
            f"para afirmar que la proporción real es {symbol} {p0_pct}."
        )
    return (
        f"Con los datos analizados no se rechaza H₀. La proporción observada de pacientes "
        f"con {disease}{kw} es {pct}, lo cual no es suficiente para afirmar que la proporción "
        f"real difiere de {p0_pct}."
    )

def _conclusion_mean(reject, mean, mu0, symbol):
    if reject:
        return (
            f"Con los datos analizados se rechaza H₀. La edad promedio observada de "
            f"{mean:.2f} años proporciona evidencia estadística suficiente para afirmar "
            f"que la edad media de la población es {symbol} {mu0:.1f} años."
        )
    return (
        f"Con los datos analizados no se rechaza H₀. La edad promedio observada de "
        f"{mean:.2f} años no es suficiente para afirmar que la edad media difiere de {mu0:.1f} años."
    )

def _conclusion_two_prop(reject, d1, d2, p1, p2, symbol, keyword):
    kw = f" con síntoma '{keyword}'" if keyword else ""
    if reject:
        return (
            f"Con los datos analizados se rechaza H₀. La proporción de pacientes con {d1}{kw} "
            f"({p1*100:.1f}%) es estadísticamente {symbol} que la de {d2}{kw} ({p2*100:.1f}%). "
            f"Existe diferencia significativa entre ambos grupos."
        )
    return (
        f"Con los datos analizados no se rechaza H₀. No existe evidencia estadística suficiente "
        f"para afirmar que la proporción de {d1}{kw} ({p1*100:.1f}%) y la de {d2}{kw} "
        f"({p2*100:.1f}%) son diferentes."
    )

def _conclusion_two_mean(reject, d1, d2, m1, m2, symbol):
    if reject:
        return (
            f"Con los datos analizados se rechaza H₀. La edad promedio de pacientes con {d1} "
            f"({m1:.2f} años) es estadísticamente {symbol} a la de {d2} ({m2:.2f} años). "
            f"Existe diferencia significativa en las edades de ambos grupos."
        )
    return (
        f"Con los datos analizados no se rechaza H₀. No existe evidencia estadística suficiente "
        f"para afirmar que la edad promedio de pacientes con {d1} ({m1:.2f} años) y con "
        f"{d2} ({m2:.2f} años) son diferentes."
    )


def _conclusion_gender_vs_disease_global(reject, p1, p2, higher_gender):
    if reject:
        if higher_gender.startswith('Ambos'):
            return (
                "Con los datos analizados se rechaza H₀. Hay diferencia significativa entre géneros, "
                "aunque ambos tienen la misma proporción de pacientes registrados."
            )
        return (
            f"Con los datos analizados se rechaza H₀. Existe evidencia estadística de que hay "
            f"una diferencia significativa en la proporción de pacientes enfermos por género. "
            f"El género {higher_gender} está más representado en los registros de enfermedad."
        )
    return (
        "Con los datos analizados no se rechaza H₀. No existe evidencia estadística suficiente "
        "para afirmar que hay diferencia en la proporción de pacientes enfermos entre los géneros."
    )


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def login_page():
    return render_login_page()

@app.route("/ingresar", methods=["POST"])
def authenticate_user():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()
    if username == "admin" and password == "HolaMundo":
        return redirect(url_for("admin_dashboard"))
    if username == "user" and password == "123":
        return redirect(url_for("user_dashboard"))
    return render_login_page("Usuario o contraseña inválidos. Por favor, intenta de nuevo.")

@app.route("/dashboard_user")
def user_dashboard():
    return render_template(
        "dashboard_user.html",
        saved_notification=session.pop("saved_notification", False),
        suggestion_condition=session.pop("suggestion_condition", ""),
        suggestion_symptoms=session.pop("suggestion_symptoms", ""),
    )

@app.route("/guardar_datos", methods=["POST"])
def save_patient_data():
    patient_name = request.form.get("patient_name", "").strip()
    age          = request.form.get("age", "").strip()
    city         = request.form.get("city", "").strip()
    condition    = request.form.get("condition", "").strip()
    symptoms     = request.form.get("symptoms", "").strip()
    visit_date   = request.form.get("visit_date", "").strip()
    gender       = request.form.get("gender", "No especificado").strip()  # Nuevo campo de género

    if not all([patient_name, age, city, condition, symptoms, visit_date]):
        return render_template("dashboard_user.html", form_error="Todos los campos del paciente son requeridos.")
    try:
        age_value = int(age)
    except ValueError:
        return render_template("dashboard_user.html", form_error="La edad debe ser un número válido.")

    with get_database_connection() as connection:
        connection.execute(
            "INSERT INTO pacientes (nombre, edad, ciudad, enfermedad, sintomas, fecha, genero) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (patient_name, age_value, city, condition, symptoms, visit_date, gender),
        )
    session["saved_notification"]  = True
    session["suggestion_condition"] = condition
    session["suggestion_symptoms"]  = symptoms
    return redirect(url_for("user_dashboard", saved="1"))

@app.route("/sugerencias", methods=["POST"])
def generate_suggestions():
    condition = request.form.get("ai_condition", "").strip()
    symptoms  = request.form.get("ai_symptoms", "").strip()

    if not condition and not symptoms:
        return render_template("sugerencias.html", error="Por favor, proporciona una enfermedad o síntomas primero.")

    prompt = f"""
        You are a medical education assistant.
        Patient information:
        Condition: {condition}
        Symptoms: {symptoms}
        Write a clear response in Spanish with these sections:
        1. General care recommendations
        2. Self-care guidance
        3. Warning signs
        4. When to seek medical attention
        Important rules:
        - Do not diagnose.
        - Do not prescribe medication as if you were a doctor.
        - Keep the answer simple and safe.
        - Format the answer in Markdown with headings and bullet points.
    """
    try:
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        ai_result = response.text if getattr(response, "text", None) else "No se generó respuesta."
    except Exception:
        ai_result = "El servicio de IA no está disponible en este momento. Por favor, intenta más tarde."

    ai_result_html = markdown.markdown(ai_result or "", extensions=["extra", "nl2br"], output_format="html")
    return render_template("sugerencias.html", result_html=ai_result_html, condition=condition)

@app.route("/dashboard_admin")
def admin_dashboard():
    with get_database_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM pacientes")
        records = cursor.fetchall()
    return render_template("dashboard_admin.html", datos=records)


 
# ── Hypothesis routes ────────────────────────────────────────────────────────

DISEASES = [
    "Gripe", "COVID-19", "Dengue", "Hipertensión",
    "Diabetes", "Asma", "Migraña", "Gastritis", "Bronquitis", "Neumonía",
]

@app.route("/hipotesis")
def hypothesis_page():
    return render_template("hipotesis.html", diseases=DISEASES)

@app.route("/hipotesis/calcular", methods=["POST"])
def calculate_hypothesis():
    test_mode = request.form.get("test_mode", "")   # one_prop | one_mean | two_prop | two_mean | genero_global

    result = None
    if test_mode == "one_prop":
        result = run_proportion_one(request.form)
    elif test_mode == "one_mean":
        result = run_mean_one(request.form)
    elif test_mode == "two_prop":
        result = run_proportion_two(request.form)
    elif test_mode == "two_mean":
        result = run_mean_two(request.form)
    elif test_mode == "genero_global":
        result = run_gender_global_proportion(request.form)
    else:
        result = {"error": "Tipo de prueba no reconocido."}

    return render_template("hipotesis.html", diseases=DISEASES, result=result, test_mode=test_mode)


@app.route("/hipotesis/genero-global", methods=["GET", "POST"])
def hypothesis_gender_global():
    if request.method == "POST":
        result = run_gender_global_proportion(request.form)
    else:
        result = None
    return render_template("hipotesis.html", diseases=DISEASES, result=result, test_mode="genero_global")


if __name__ == "__main__":
    app.run(debug=True)