"""Métriques d'évaluation communes aux différents modèles du projet."""

from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def evaluer(y_vrai, y_predit) -> dict:
    """Calcule les trois métriques retenues pour l'ensemble du travail.

    L'exactitude est conservée pour permettre la comparaison avec la
    littérature, bien qu'elle soit peu informative sur une cible aussi
    déséquilibrée. Le kappa de Cohen est la métrique de référence de
    l'étude de Gräßer et al. Le F1 macroscopique rend compte de la
    classe neutre, minoritaire.
    """
    return {
        "exactitude": accuracy_score(y_vrai, y_predit),
        "kappa": cohen_kappa_score(y_vrai, y_predit),
        "f1_macro": f1_score(y_vrai, y_predit, average="macro"),
    }