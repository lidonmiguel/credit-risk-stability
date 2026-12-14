"""Traducción de variables (explain.describe) y reason codes."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.explain.describe import FeatureDictionary, load_definitions
from credit_risk.explain.reason_codes import top_reasons

DEFS = pd.DataFrame(
    {
        "Variable": ["birth_259D", "pmts_dpd_1073P", "pmts_month_158T", "pmts_month_706T",
                     "credamount_770A", "pmts_dpd_1073"],
        "Description": ["Date of birth of the person.", "Days past due of the payment.",
                        "Month of payment for a closed contract.",
                        "Month of payment for active contract.", "Loan amount.", "decoy"],
    }
)  # fmt: skip
TABLES = ["person_1", "credit_bureau_a_2", "credit_bureau_a_2_active"]


def _dict(tmp_path, swaps=(("pmts_month_158T", "pmts_month_706T"),)):
    path = tmp_path / "defs.csv"
    DEFS.to_csv(path, index=False)
    return FeatureDictionary(load_definitions(path, swaps), TABLES)


def test_swapped_pair_is_corrected(tmp_path):
    d = _dict(tmp_path)
    assert d.definitions["pmts_month_158T"] == "Month of payment for active contract."
    assert d.definitions["pmts_month_706T"] == "Month of payment for a closed contract."
    assert _dict(tmp_path, swaps=()).definitions["pmts_month_158T"].endswith("closed contract.")


def test_static_one_level_two_level_and_counts(tmp_path):
    d = _dict(tmp_path)
    assert d.text("credamount_770A") == "Loan amount"
    age = d.describe("person_1_birth_259D_days_max")
    assert (age.table, age.column, age.aggregation) == ("person_1", "birth_259D", "máximo")
    assert "días antes de la decisión" in age.text and "personas de la solicitud" in age.text
    two = d.describe("credit_bureau_a_2_active_pmts_dpd_1073P_pos_share_mean")
    assert two.table == "credit_bureau_a_2_active"  # el prefijo más largo gana
    assert two.column == "pmts_dpd_1073P"  # la columna más larga gana ("…1073" es un señuelo)
    assert two.aggregation == "cuota de meses con incidencia → media"
    assert (
        d.text("credit_bureau_a_2_active_n_records")
        == "Nº de registros (buró A, pagos de contratos activos)"
    )


def test_reason_codes_only_risk_increasing_contributions():
    contrib = pd.DataFrame(
        {"a": [0.5, -0.1], "b": [0.2, -0.3], "c": [-0.4, 0.05], "d": [0.1, -0.2], "e": [0.3, 0.0]}
    )
    out = top_reasons(contrib, k=4, text=str.upper)
    assert out.iloc[0].tolist() == ["A", "E", "B", "D"]
    # segunda solicitud: solo "c" sube el riesgo; el resto de huecos quedan vacíos
    assert out.iloc[1, 0] == "C" and out.iloc[1, 1:].isna().all()
    assert np.isclose(out.attrs["contributions"].iloc[0, 0], 0.5)


def test_letter_has_exactly_the_internal_reasons_including_age():
    """Decisión de ADR-009: la carta no oculta motivos; solo puede cambiar la redacción."""
    import inspect

    from credit_risk.config import load_config
    from credit_risk.explain.reason_codes import letter_reasons, reason_record

    age = "person_1_birth_259D_days_max"
    contrib = pd.DataFrame(
        {age: [0.9, 0.0, -0.2], "annuity_780A": [0.3, 0.4, 0.1], "x": [0.1, -0.1, 0.05]},
        index=pd.Index([10, 11, 12], name="case_id"),
    )
    record = reason_record(top_reasons(contrib, k=4, text=lambda f: f"tech:{f}"))
    wording = load_config("configs/base.yaml").explain.reason_wording
    letter = letter_reasons(record, wording)

    key = ["case", "rank", "feature"]
    pd.testing.assert_frame_equal(letter[key], record[key])  # mismos motivos y mismo orden
    first = letter[(letter["case"] == 10) & (letter["rank"] == 1)].iloc[0]
    assert first["feature"] == age and first["text"] == wording[age]  # la edad sale, redactada
    assert len(letter[letter["case"] == 12]) == 2  # huecos sin motivo: no se inventan
    # no hay forma de quitar motivos: la redacción vacía se rechaza y no existe filtro
    with pytest.raises(ValueError, match="escala"):
        letter_reasons(record, {age: ""})
    assert list(inspect.signature(letter_reasons).parameters) == ["record", "wording"]
    assert all(isinstance(w, str) and w.strip() for w in wording.values())


# --------------------------------------------------------------------------- estrategia
def test_cutoffs_bands_and_swap_set():
    from credit_risk.evaluation.strategy import band_table, decision_summary, fit_cutoffs, swap_set

    rng = np.random.default_rng(0)
    pd_ = rng.beta(1, 25, 50_000)
    y = rng.binomial(1, pd_)
    cut = fit_cutoffs(pd_, approval_rate=0.8, review_rate=0.1)
    dec = cut.decide(pd_)
    s = decision_summary(y, dec).set_index("decision")
    assert s.loc["aprobar", "share"] == pytest.approx(0.8, abs=0.01)
    assert s.loc["revisar", "share"] == pytest.approx(0.1, abs=0.01)
    assert s.loc["aprobar", "default_rate"] < s.loc["denegar", "default_rate"]
    bands = band_table(y, pd_, cut)
    assert bands["n"].sum() == len(y) and bands["cum_approval_rate"].iloc[-1] == pytest.approx(1)
    assert bands["default_rate"].iloc[0] < bands["default_rate"].iloc[-1]  # mejor banda primero
    # swap-set: un modelo con ruido aprueba a otros; los que "entran" son peores
    noisy = pd_ * np.exp(rng.normal(0, 1, len(pd_)))
    a = pd_ <= np.quantile(pd_, 0.8)
    b = noisy <= np.quantile(noisy, 0.8)
    sw = swap_set(y, a, b).set_index("grupo")
    assert sw["n"].sum() == len(y)
    assert (
        sw.loc["sale (solo el actual aprueba)", "default_rate"]
        > sw.loc["entra (solo el nuevo aprueba)", "default_rate"]
    )


def test_group_report_air_and_oe():
    from credit_risk.evaluation.fairness import group_report

    rng = np.random.default_rng(1)
    n = 20_000
    grp = rng.choice(["a", "b"], n)
    pd_ = np.where(grp == "a", 0.02, 0.06) * np.exp(rng.normal(0, 0.3, n))
    y = rng.binomial(1, np.clip(pd_ * np.where(grp == "b", 0.5, 1.0), 0, 1))  # b sobreestimado
    df = pd.DataFrame({"g": grp, "target": y, "pd": pd_, "approved": pd_ < 0.04})
    r = group_report(df, "g").set_index("g")
    assert r.loc["a", "air"] == 1 and r.loc["b", "air"] < 0.8 and r.loc["b", "air_alert"]
    assert r.loc["b", "oe"] == pytest.approx(0.5, abs=0.1) and r.loc["a", "oe"] == pytest.approx(
        1.0, abs=0.1
    )
