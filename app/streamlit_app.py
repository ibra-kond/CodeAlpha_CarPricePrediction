"""Streamlit application. Works alone: it loads the model directly, without the API."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from car_price.config import REPORTS_DIR  # noqa: E402
from car_price.data import CATEGORIES, FEATURES, SchemaError, infer_vehicle_type, read_csv  # noqa: E402
from car_price.monitoring import log_prediction  # noqa: E402
from car_price.predict import ModelUnavailableError, Predictor  # noqa: E402

MAX_ROWS = 10_000
OTHER = "__other__"
EXAMPLE = {
    "Car_Name": "swift",
    "Year": 2014,
    "Present_Price": 6.87,
    "Driven_kms": 42450,
    "Fuel_Type": "Diesel",
    "Selling_type": "Dealer",
    "Transmission": "Manual",
    "Owner": 0,
    "Vehicle_Type": "car",
}

TEXT = {
    "en": {
        "lang": "en",
        "title": "Used vehicle price estimate",
        "demo": "**Educational model** trained on about 300 Indian listings no later than 2018. "
        "Do not use it to set a real price.",
        "tabs": ["Prediction", "Batch CSV", "Model & limits"],
        "name": "Model name",
        "other": "Other model…",
        "other_name": "Name of the other model",
        "type": "Vehicle type",
        "car": "Car",
        "two_wheeler": "Two-wheeler",
        "Present_Price": "Price when new (lakh INR)",
        "Year": "Year",
        "Driven_kms": "Kilometres driven",
        "Fuel_Type": "Fuel",
        "Selling_type": "Seller",
        "Transmission": "Gearbox",
        "Owner": "Previous owners",
        "submit": "Estimate the price",
        "estimate": "Estimated selling price",
        "range": "80% range",
        "range_help": "About 8 vehicles out of 10 similar to the training data sell within "
        "this range.",
        "unit": "lakh INR",
        "hint": "1 lakh = 100,000 rupees (unit assumed, not stated by the source).",
        "why": "What drives this estimate",
        "why_help": "Effect of replacing one characteristic at a time by that of a typical vehicle "
        "of the same type. Effects do not add up exactly.",
        "col_factor": "Characteristic",
        "col_value": "This vehicle",
        "col_ref": "Typical vehicle",
        "col_effect": "Effect (lakh INR)",
        "unused": "The selected model uses only the price when new and the year: it loses "
        "{loss:.1%} per year of age. The other fields are checked and trigger warnings, but do "
        "not change the estimate, because on this small dataset they did not improve the error "
        "by a clear margin.",
        "curve": "Estimate for the same vehicle, by year",
        "batch_help": "Upload a CSV with these columns: {cols}. `Vehicle_Type` "
        "(car / two_wheeler) is needed only for unknown model names.",
        "template": "Download an example file",
        "upload": "CSV file",
        "too_many": "The file has more than {n} rows. Please split it.",
        "batch_ok": "{ok} row(s) estimated, {bad} row(s) with an error.",
        "errors": "Rows to correct",
        "line": "Line",
        "problem": "Problem",
        "export": "Download the results",
        "perf": "Performance on {n} vehicles never seen in training",
        "mae": "Average error (MAE)",
        "ape": "Median relative error",
        "cov": "Real prices inside the 80% range",
        "ci": "95% interval of the average error: {lo:.2f} to {hi:.2f} {unit}.",
        "cv": "Cross-validated comparison",
        "cv_note": "A more complex model is kept only if it wins by more than one standard "
        "deviation. None did, so the simplest reliable rule is used.",
        "figs": {
            "test_predictions": "Test predictions with their 80% range. On the dashed line, "
            "the prediction is exact.",
            "model_comparison": "Error of each candidate. Lower is better.",
            "retention_by_age": "Vehicles lose value steadily with age.",
            "permutation_importance": "Error increase when a column is shuffled.",
        },
        "limits": "Limits",
        "limits_text": """
- About 300 listings, one country, prices no later than 2018: today's prices are different.
- No brand, engine power, condition or location in the data.
- Expensive cars are rare, so their errors are larger.
- The estimate is an association, not a guarantee of sale.

**Before any real use**: recent local data with the same columns, enough volume (at least
several thousand sales), retraining, validation on the target market, then a pilot phase.""",
        "missing": "The model is not available. Train it with `make train`.",
        "bad": "This vehicle cannot be estimated: {e}",
    },
    "fr": {
        "lang": "fr",
        "title": "Estimation du prix d'un véhicule d'occasion",
        "demo": "**Modèle pédagogique** entraîné sur environ 300 annonces indiennes, au plus "
        "tard de 2018. Ne l'utilisez pas pour fixer un prix réel.",
        "tabs": ["Prédiction", "Fichier CSV", "Modèle et limites"],
        "name": "Modèle du véhicule",
        "other": "Autre modèle…",
        "other_name": "Nom de l'autre modèle",
        "type": "Type de véhicule",
        "car": "Voiture",
        "two_wheeler": "Deux-roues",
        "Present_Price": "Prix neuf (lakh INR)",
        "Year": "Année",
        "Driven_kms": "Kilométrage",
        "Fuel_Type": "Carburant",
        "Selling_type": "Vendeur",
        "Transmission": "Boîte de vitesses",
        "Owner": "Propriétaires précédents",
        "submit": "Estimer le prix",
        "estimate": "Prix de vente estimé",
        "range": "Fourchette à 80 % ",
        "range_help": "Environ 8 véhicules sur 10 comparables aux données d'entraînement se "
        "vendent dans cette fourchette.",
        "unit": "lakh INR",
        "hint": "1 lakh = 100 000 roupies (unité supposée, la source ne la précise pas).",
        "why": "Ce qui explique cette estimation",
        "why_help": "Effet du remplacement d'une caractéristique à la fois par celle d'un "
        "véhicule typique du même type. La somme des effets n'est pas exacte.",
        "col_factor": "Caractéristique",
        "col_value": "Ce véhicule",
        "col_ref": "Véhicule typique",
        "col_effect": "Effet (lakh INR)",
        "unused": "Le modèle retenu n'utilise que le prix neuf et l'année : il retire "
        "{loss:.1%} par année d'âge. Les autres champs sont vérifiés et déclenchent des "
        "avertissements, mais ne changent pas l'estimation : sur ce petit jeu de données, ils "
        "ne réduisaient pas nettement l'erreur.",
        "curve": "Estimation du même véhicule selon l'année",
        "batch_help": "Importez un CSV avec ces colonnes : {cols}. `Vehicle_Type` "
        "(car / two_wheeler) n'est utile que pour un modèle inconnu.",
        "template": "Télécharger un fichier d'exemple",
        "upload": "Fichier CSV",
        "too_many": "Le fichier dépasse {n} lignes. Merci de le découper.",
        "batch_ok": "{ok} ligne(s) estimée(s), {bad} ligne(s) en erreur.",
        "errors": "Lignes à corriger",
        "line": "Ligne",
        "problem": "Problème",
        "export": "Télécharger les résultats",
        "perf": "Performance sur {n} véhicules jamais vus à l'entraînement",
        "mae": "Erreur moyenne (MAE)",
        "ape": "Erreur relative médiane",
        "cov": "Prix réels dans la fourchette à 80 %",
        "ci": "Intervalle à 95 % de l'erreur moyenne : {lo:.2f} à {hi:.2f} {unit}.",
        "cv": "Comparaison en validation croisée",
        "cv_note": "Un modèle plus complexe n'est gardé que s'il gagne de plus d'un écart-type. "
        "Aucun n'y parvient : la règle fiable la plus simple est donc utilisée.",
        "figs": {
            "test_predictions": "Prédictions sur le test avec leur fourchette à 80 %. Sur la "
            "ligne pointillée, la prédiction est exacte.",
            "model_comparison": "Erreur de chaque candidat. Plus bas est meilleur.",
            "retention_by_age": "Les véhicules perdent régulièrement de la valeur avec l'âge.",
            "permutation_importance": "Hausse de l'erreur quand une colonne est mélangée.",
        },
        "limits": "Limites",
        "limits_text": """
- Environ 300 annonces, un seul pays, prix au plus tard de 2018 : les prix actuels diffèrent.
- Ni marque, ni puissance, ni état, ni lieu dans les données.
- Les voitures chères sont rares : leurs erreurs sont plus grandes.
- L'estimation est une association, pas une garantie de vente.

**Avant un usage réel** : des données locales et récentes aux mêmes colonnes, un volume suffisant
(au moins plusieurs milliers de ventes), un réentraînement, une validation sur le marché visé,
puis une phase pilote.""",
        "missing": "Le modèle n'est pas disponible. Entraînez-le avec `make train`.",
        "bad": "Ce véhicule ne peut pas être estimé : {e}",
    },
}


@st.cache_resource
def load_predictor() -> Predictor:
    return Predictor.load()


@st.cache_data
def load_metrics() -> dict:
    return json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))


def vehicle_form(t: dict, names: list[str]) -> None:
    """Input form; the submitted vehicle is kept in the session."""
    options = [*names, OTHER]
    name = st.selectbox(
        t["name"],
        options,
        index=options.index("swift") if "swift" in names else 0,
        format_func=lambda n: t["other"] if n == OTHER else n,
        key="name",
    )
    is_other = name == OTHER
    with st.form("vehicle"):
        if is_other:
            name = st.text_input(t["other_name"], max_chars=80, key="other_name")
        kind = "car" if is_other else infer_vehicle_type(name) or "car"
        kinds = list(CATEGORIES["Vehicle_Type"])
        kind = st.selectbox(
            t["type"],
            kinds,
            index=kinds.index(kind),
            format_func=lambda k: t[k],
            disabled=not is_other,
            key=f"kind_{name if not is_other else OTHER}",
        )
        left, right = st.columns(2)
        record = {
            "Present_Price": left.number_input(
                t["Present_Price"], 0.01, 1000.0, EXAMPLE["Present_Price"], step=0.1, key="price"
            ),
            "Year": right.number_input(t["Year"], 1950, 2035, EXAMPLE["Year"], key="year"),
            "Driven_kms": left.number_input(
                t["Driven_kms"], 0, 2_000_000, EXAMPLE["Driven_kms"], step=1000, key="kms"
            ),
            "Owner": right.number_input(t["Owner"], 0, 10, EXAMPLE["Owner"], key="owner"),
            "Fuel_Type": left.selectbox(
                t["Fuel_Type"], CATEGORIES["Fuel_Type"], index=1, key="fuel"
            ),
            "Selling_type": right.selectbox(
                t["Selling_type"], CATEGORIES["Selling_type"], key="seller"
            ),
            "Transmission": left.selectbox(
                t["Transmission"], CATEGORIES["Transmission"], key="gearbox"
            ),
        }
        if st.form_submit_button(t["submit"], type="primary"):
            st.session_state["record"] = {"Car_Name": name, "Vehicle_Type": kind, **record}
            st.session_state["to_log"] = True


def show_result(t: dict, predictor: Predictor) -> None:
    record = st.session_state.get("record", EXAMPLE)
    try:
        result = predictor.predict_one(record, t["lang"])
    except SchemaError as exc:
        st.error(t["bad"].format(e=exc))
        return
    if st.session_state.pop("to_log", False):
        log_prediction(record, result)
    st.caption(f"{record['Car_Name']} · {record['Year']}")
    st.metric(t["estimate"], f"{result.estimate:.2f} {t['unit']}", help=t["hint"])
    st.markdown(
        f"**{t['range']}: {result.lower:.2f} – {result.upper:.2f} {t['unit']}**",
        help=t["range_help"],
    )
    st.caption(f"≈ {result.estimate * 100_000:,.0f} INR. {t['hint']}")
    for message in result.warnings:
        st.warning(message)


def show_details(t: dict, predictor: Predictor) -> None:
    record = st.session_state.get("record", EXAMPLE)
    try:
        factors = predictor.explain(record)
    except SchemaError:
        return
    left, right = st.columns(2)
    with left:
        st.subheader(t["why"], help=t["why_help"])
        table = pd.DataFrame(
            [
                {
                    t["col_factor"]: t[f.feature],
                    t["col_value"]: str(f.value),
                    t["col_ref"]: str(f.reference),
                    t["col_effect"]: round(f.effect, 2),
                }
                for f in factors
                if abs(f.effect) > 1e-9
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        loss = predictor.metadata["model_parameters"].get("yearly_loss")
        if loss is not None:
            st.info(t["unused"].format(loss=loss))
    with right:
        st.subheader(t["curve"])
        kind = predictor.predict_one(record).vehicle_type
        low, high = predictor.metadata["domain"]["numeric"][kind]["Year"]
        rows = pd.DataFrame([record | {"Year": y} for y in range(int(low), int(high) + 1)])
        curve = predictor.predict_table(rows)
        base = alt.Chart(curve).encode(x=alt.X("Year:O", title=t["Year"]))
        tips = [alt.Tooltip(c, format=".2f") for c in ("estimate", "lower", "upper")]
        band = base.mark_area(opacity=0.15, color="#257de0").encode(
            y=alt.Y("lower:Q", title=t["unit"]), y2="upper:Q"
        )
        line = base.mark_line(color="#257de0", strokeWidth=2, point=True).encode(
            y="estimate:Q", tooltip=["Year:O", *tips]
        )
        st.altair_chart(band + line, width="stretch")


def batch_tab(t: dict, predictor: Predictor) -> None:
    st.markdown(t["batch_help"].format(cols=", ".join(f"`{c}`" for c in FEATURES)))
    template = pd.DataFrame([EXAMPLE])[FEATURES].to_csv(index=False)
    st.download_button(t["template"], template, "example.csv", "text/csv")
    upload = st.file_uploader(t["upload"], type="csv", key="upload")
    if upload is None:
        return
    try:
        raw = read_csv(io.BytesIO(upload.getvalue()))
        if len(raw) > MAX_ROWS:
            st.error(t["too_many"].format(n=MAX_ROWS))
            return
        result = predictor.predict_table(raw, t["lang"])
    except SchemaError as exc:
        st.error(str(exc))
        return
    failed = result["error"] != ""
    st.success(t["batch_ok"].format(ok=int((~failed).sum()), bad=int(failed.sum())))
    st.dataframe(result, hide_index=True, width="stretch")
    if failed.any():
        st.subheader(t["errors"])
        errors = pd.DataFrame(
            {t["line"]: result.index[failed] + 2, t["problem"]: result.loc[failed, "error"]}
        )
        st.dataframe(errors, hide_index=True, width="stretch")
    st.download_button(t["export"], result.to_csv(index=False), "estimates.csv", "text/csv")


def model_tab(t: dict, predictor: Predictor) -> None:
    metrics = load_metrics()
    test, name = metrics["test"], metrics["selected_model"]
    scores = test["models"][name]
    st.subheader(t["perf"].format(n=test["rows"]))
    a, b, c = st.columns(3)
    a.metric(t["mae"], f"{scores['mae']:.2f} {t['unit']}")
    b.metric(t["ape"], f"{scores['median_ape']:.1%}")
    c.metric(t["cov"], f"{test['coverage']:.0%}")
    low, high = test["ci95"]["mae"]
    st.caption(t["ci"].format(lo=low, hi=high, unit=t["unit"]))
    st.subheader(t["cv"])
    if name == metrics["selection"]["chosen_by_rule"] == "depreciation_rule":
        st.markdown(t["cv_note"])
    table = pd.DataFrame(metrics["cv_random"]).T[["mae_mean", "mae_std"]].astype(float)
    st.dataframe(table.sort_values("mae_mean").round(3), width="stretch")
    columns = st.columns(2)
    for i, (figure, caption) in enumerate(t["figs"].items()):
        columns[i % 2].image(REPORTS_DIR / "figures" / f"{figure}.png", caption=caption)
    st.subheader(t["limits"])
    st.markdown(t["limits_text"])
    st.caption(f"{name} · {predictor.version}")


def main() -> None:
    st.set_page_config(page_title="Used vehicle price", page_icon="🚗", layout="wide")
    choice = st.sidebar.radio("Language / Langue", ["English", "Français"], key="language")
    t = TEXT["en" if choice == "English" else "fr"]
    st.title(t["title"])
    st.info(t["demo"])
    try:
        predictor = load_predictor()
    except ModelUnavailableError:
        st.error(t["missing"])
        return
    first, second, third = st.tabs(t["tabs"], key="tabs", on_change="rerun")
    with first:
        left, right = st.columns(2)
        with left:
            vehicle_form(t, predictor.metadata["domain"]["names"])
        with right:
            show_result(t, predictor)
        show_details(t, predictor)
    with second:
        batch_tab(t, predictor)
    with third:
        model_tab(t, predictor)


main()
