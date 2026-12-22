"""User messages in English and French."""

from __future__ import annotations

LABELS = {
    "en": {
        "Car_Name": "Model name",
        "Year": "Year",
        "Present_Price": "Price when new",
        "Selling_Price": "Selling price",
        "Driven_kms": "Kilometres driven",
        "Fuel_Type": "Fuel",
        "Selling_type": "Seller",
        "Transmission": "Gearbox",
        "Owner": "Previous owners",
        "Vehicle_Type": "Vehicle type",
        "car": "cars",
        "two_wheeler": "two-wheelers",
    },
    "fr": {
        "Car_Name": "Modèle du véhicule",
        "Year": "Année",
        "Present_Price": "Prix neuf",
        "Selling_Price": "Prix de vente",
        "Driven_kms": "Kilométrage",
        "Fuel_Type": "Carburant",
        "Selling_type": "Vendeur",
        "Transmission": "Boîte de vitesses",
        "Owner": "Propriétaires précédents",
        "Vehicle_Type": "Type de véhicule",
        "car": "voitures",
        "two_wheeler": "deux-roues",
    },
}

TEMPLATES = {
    "en": {
        "missing": "{label} ({column}): value is missing",
        "not_number": "{label} ({column}): '{value}' is not a number",
        "not_integer": "{label} ({column}): {value:g} must be a whole number",
        "bounds": "{label} ({column}): {value:g} must be {sign} {low:g} and <= {high:g}",
        "category": "{label} ({column}): '{value}' is unknown, expected {expected}",
        "type_unknown": "{label} ({column}): cannot be deduced from '{value}', please provide it "
        "({expected})",
        "range": "{label} ({column}) = {value:g} is outside the training range for {segment} "
        "({low:g} to {high:g}). The estimate is an extrapolation.",
        "rare": "{label} ({column}) = {value}: only {count} training example(s) for {segment}.",
        "name_unseen": "Model name '{value}' was not in the training data.",
    },
    "fr": {
        "missing": "{label} ({column}) : valeur manquante",
        "not_number": "{label} ({column}) : « {value} » n'est pas un nombre",
        "not_integer": "{label} ({column}) : {value:g} doit être un nombre entier",
        "bounds": "{label} ({column}) : {value:g} doit être {sign} {low:g} et <= {high:g}",
        "category": "{label} ({column}) : « {value} » est inconnu, valeurs attendues : {expected}",
        "type_unknown": "{label} ({column}) : impossible à déduire de « {value} », merci de "
        "l'indiquer ({expected})",
        "range": "{label} ({column}) = {value:g} est hors du domaine d'entraînement pour les "
        "{segment} ({low:g} à {high:g}). L'estimation est une extrapolation.",
        "rare": "{label} ({column}) = {value} : seulement {count} exemple(s) d'entraînement pour "
        "les {segment}.",
        "name_unseen": "Le modèle « {value} » était absent des données d'entraînement.",
    },
}


def message(key: str, lang: str = "en", column: str = "", segment: str = "", **values) -> str:
    """Build one message in the requested language."""
    labels = LABELS[lang]
    return TEMPLATES[lang][key].format(
        label=labels.get(column, column), column=column, segment=labels.get(segment, ""), **values
    )
