# Informe de validación independiente — `credit-risk-pd` v1 (`lgbm_champion_strict`)

> Escrito desde el papel de validación de modelos: el equipo de desarrollo propone y
> validación contrasta, con sus propias pruebas. Cifras reproducibles con
> `python scripts/validation_tests.py` (→ `reports/validation/`) y los informes de
> `reports/metrics/` y `reports/monitoring/`. Fecha: 2026-12-14.

## 1. Resumen ejecutivo

**Conclusión: APTO CON CONDICIONES** para decisión automática de admisión en consumo, con
revisión manual en la franja intermedia.

- **Discriminación sólida y estable** en el periodo fuera de tiempo (OOT, semanas 77–91):
  - Gini 0,69, con pendiente semanal positiva;
  - métrica de estabilidad 0,666, frente a 0,564 de la scorecard de referencia.
- **Calibración:**
  - correcta donde se ajustó (Hosmer–Lemeshow p = 0,16);
  - en el OOT sobreestima el riesgo (O/E 0,88), sobre todo en los mejores grados (O/E 0,53
    en G1), porque la tasa de impago sigue cayendo.
- **Condiciones:**
  - **C1:** recalibración por evento antes de usar la PD en pricing o provisiones (F-02).
  - **C2:** cumplimiento normativo resuelve el uso de la edad (F-03).
  - **C3:** el control de entrada es obligatorio en producción (F-01).
  - **C4:** Riesgos ratifica la política 80/10 (F-07).
- **No apto** para pricing basado en PD sin la condición C1.

## 2. Revisión de datos

| Prueba | Resultado | Evidencia |
|---|---|---|
| Sin fuga temporal | ✅ Superada | Política `strict` (ADR-005): se anulan los registros con fecha posterior a `date_decision` y los agregados con ventana que la cruza. Tests en `tests/test_leakage.py`. Con la política de Kaggle (`competition`), el OOT mejora +0,003; el test oculto, +0,020 (ADR-011): la política sí cambia la información disponible. |
| Contrato de tipos | ✅ Superada | Cast estricto contra `artifacts/schema.json`. En todo train, 0 valores no nulos anulados y 0 decimales truncados; un valor no representable hace fallar el proceso. |
| Representatividad desarrollo → OOT | ✅ Superada | PSI del score ≤ 0,02 en las 15 semanas del OOT. CSI máximo de las 20 variables con más SHAP: 0,11 (`days30_165L`), por debajo de 0,25. |
| Nulos | ✅ Documentada | LightGBM trata el nulo como categoría propia. Los centinelas y los códigos de ausencia se convierten en nulo con flag (ADR-005). Control fail-loud de la proporción de nulos por variable frente al OOT (ADR-011). |
| Periodo de entrenamiento | ⚠️ Observación | Semanas 10–66; las 0–9 se excluyen (otro régimen de cobertura, que el control de entrada detecta). Las 67–91 no entran en el modelo final (embargo, calibración y OOT). Ver F-05. |

## 3. Revisión conceptual

| Prueba | Resultado | Evidencia |
|---|---|---|
| Monotonía con sentido de negocio | ✅ Superada | 114 restricciones derivadas de la WoE monótona (ADR-008). Verificadas con el modelo entrenado: 0 violaciones con el método `basic`. Los métodos `advanced`/`intermediate` las violan con nulos en train (bug de LightGBM, ADR-009; reproducción en `scripts/repro_lgbm_monotone.py`). |
| Variables protegidas | ⚠️ Condición C2 | El sexo no es input. **La edad sí** (`person_1_birth_259D_days_max`, 4.ª variable por \|SHAP\|). Sin ella: −0,021 de estabilidad y AIR de < 25 de 0,73 → 0,84. Se mantiene, con el challenger sin edad registrado y pendiente de cumplimiento (ADR-009). |
| Definición de impago y horizonte | ⚠️ Limitación | La competición no publica la definición del `target`. Se asume impago a 90 días: el retraso de la etiqueta es de meses (ADR-010). |
| Explicabilidad | ✅ Superada | Reason codes SHAP (solo contribuciones que suben el riesgo). La carta lleva los mismos motivos que el registro interno, con redacción neutra (test). La API devuelve los motivos con cada decisión. |
| Estrategia de decisión | ⚠️ Condición C4 | Cortes fijados en la ventana 69–76 para un 80 % de aprobación y un 10 % de revisión: aprobar si PD ≤ 3,05 %, denegar si PD > 5,59 %. Es un supuesto de negocio sin ratificar. |

## 4. Pruebas cuantitativas

### 4.1 Discriminación: OOF frente a OOT

| Muestra | Gini (AUC) | Gini semanal medio | Pendiente | Estabilidad |
|---|---|---|---|---|
| OOF (folds temporales) | 0,633 | 0,631 | +0,0002 | 0,614 |
| OOT 77–91 | 0,691 | 0,683 | +0,0028 | 0,666 |

- **No hay caída OOF → OOT** (+5,8 pp): el criterio de caída tolerable < 5 pp se cumple con
  holgura.
- Que el OOT supere al OOF tiene explicación. Los folds validan en periodos anteriores, con
  menos historia y la perturbación post-COVID. El OOT usa un modelo final con más semanas.
- **No es prueba de rendimiento futuro.** En el leaderboard privado de Kaggle (test
  posterior) la estabilidad es 0,403, por debajo del techo honesto de ≈ 0,53 (F-01).

### 4.2 Calibración por grado de la escala maestra

PD calibrada (Platt ajustado en 69–76). Test binomial por grado,
z = (O − E)/√Σp(1−p). Escala: G1 < 0,5 % ≤ G2 < 1 % ≤ G3 < 2 % ≤ G4 < 3 % ≤ G5 < 5 % ≤ G6 < 10 %
≤ G7 < 20 % ≤ G8.

| Grado | n OOT | Impago real | PD media | O/E OOT | p-valor OOT | O/E calibración 69–76 |
|---|---|---|---|---|---|---|
| G1 | 46.707 | 0,14 % | 0,26 % | **0,53** | < 0,001 | 0,83 |
| G2 | 32.561 | 0,53 % | 0,73 % | **0,73** | < 0,001 | 0,82 |
| G3 | 30.987 | 1,18 % | 1,43 % | 0,83 | < 0,001 | 1,07 |
| G4 | 14.650 | 2,08 % | 2,45 % | 0,85 | 0,004 | 1,10 |
| G5 | 14.603 | 3,51 % | 3,85 % | 0,91 | 0,03 | 0,99 |
| G6 | 12.673 | 6,54 % | 6,95 % | 0,94 | 0,07 | 1,06 |
| G7 | 5.499 | 12,77 % | 13,58 % | 0,94 | 0,08 | 1,00 |
| G8 | 1.781 | 25,77 % | 29,17 % | 0,88 | 0,001 | 0,93 |

- **Hosmer–Lemeshow (10 grupos):**
  - ventana de calibración: χ² = 11,8 (p = 0,16), no se rechaza;
  - OOT: χ² = 88,9 (p < 10⁻¹⁵), se rechaza.
- **Lectura:**
  - la PD sobreestima en todos los grados del OOT;
  - la desviación es mucho mayor en los mejores (G1–G2), que concentran el 50 % de las
    solicitudes;
  - el orden se conserva (el Gini no se resiente): es un cambio de nivel y de pendiente de
    la calibración, no de ranking.
- **Impacto:**
  - conservador para capital y provisiones;
  - perjudica el pricing de los mejores clientes;
  - con los cortes fijos, aprueba algo menos de lo previsto (78,6 % frente al 80 %).

### 4.3 Benchmark (OOT 77–91)

| Modelo | Variables | AUC | Gini semanal | Pendiente | Estabilidad | ECE | O/E |
|---|---|---|---|---|---|---|---|
| **Champion** `lgbm_champion_strict` | 209 | 0,845 | 0,683 | +0,0028 | **0,666** | 0,0029 | 0,88 |
| Tuned (sospechosas de desfase, bloqueado) | 236 | 0,849 | 0,690 | +0,0020 | 0,673 | 0,0032 | 0,87 |
| Sin edad (cumplimiento pendiente) | 208 | 0,835 | 0,662 | +0,0018 | 0,645 | 0,0027 | 0,89 |
| `competition` (solo referencia) | 209 | 0,846 | 0,686 | +0,0022 | 0,669 | 0,0028 | 0,88 |
| Scorecard WoE (benchmark regulatorio) | 186 | 0,797 | 0,584 | +0,0045 | 0,564 | 0,0051 | 0,82 |

- **Frente a la scorecard:** +0,102 de estabilidad. A la misma tasa de aprobación (80 %), el
  swap-set es favorable: entran 9.291 solicitudes con un 1,5 % de impago y salen 9.291 con
  un 5,1 %.
- **Frente al tuned:** gana en métrica (+0,007), pero lo bloquea la regla de gobierno: usa 21
  variables sospechosas de desfase (ADR-010).

### 4.4 Sensibilidad: sin las 5 variables más importantes

Se reentrena el champion (mismos hiperparámetros y protocolo) sin las 5 primeras por
|SHAP| medio en el OOT:
- `annuity_780A`;
- `credit_bureau_a_1_numberofcontrsvalue_358L_max`;
- `credit_bureau_a_1_dpdmaxdateyear_596T_months_mean`;
- `person_1_birth_259D_days_max`;
- `mobilephncnt_593L`.

| | Champion (209) | Sin top 5 (204) | Δ |
|---|---|---|---|
| AUC OOT | 0,845 | 0,826 | −0,019 |
| Gini semanal medio OOT | 0,683 | 0,645 | −0,038 |
| Pendiente OOT | +0,0028 | +0,0018 | −0,0010 |
| **Estabilidad OOT** | 0,666 | 0,628 | **−0,038 (−5,7 %)** |
| Estabilidad OOF | 0,614 | 0,577 | −0,038 |
| ECE OOT / O/E OOT | 0,0029 / 0,88 | 0,0027 / 0,89 | ≈ 0 |

- **El modelo se degrada con suavidad.** Sin sus 5 variables más importantes (el 20 % del
  \|SHAP\| total) pierde 0,038 de estabilidad. Sigue 0,064 por encima de la scorecard y la
  calibración no cambia: no depende de una sola fuente ni de una variable frágil.
- La caída es la misma en el OOF y en el OOT (−0,038): el resultado no es un artefacto del
  periodo.
- Ninguna variable concentra el riesgo de modelo. La de más peso, la anualidad (5,7 % del
  \|SHAP\|), es un dato de la propia solicitud.
- **Hallazgo de proceso (corregido):** el primer reentreno de esta prueba no excluyó nada y
  dio métricas idénticas al champion. Los patrones llegaron con un `\r` de fin de línea de
  Windows y `train` solo fallaba si *ningún* patrón coincidía. Ahora falla si *alguno* no
  coincide (test `test_exclude_pattern_that_matches_nothing_fails`).

## 5. Hallazgos

| ID | Severidad | Hallazgo | Recomendación |
|---|---|---|---|
| F-01 | **Alta** | Rendimiento en un periodo posterior muy por debajo del OOT. Privado de Kaggle 0,403, frente al techo honesto de ≈ 0,53. El test oculto se sale del perfil de nulos de entrada, con `strict` y con `competition` (ADR-011). | Control de entrada obligatorio en producción (C3), ya en la API y el notebook. Investigar qué variables cambian de cobertura (issue abierta). Reentrenar con 10–91 antes del despliegue. |
| F-02 | **Alta** (pricing) / Media (admisión) | OOT descalibrado: O/E 0,88 global y 0,53 en G1. Hosmer–Lemeshow rechaza. | Recalibración por evento (4 semanas seguidas con O/E fuera de rango), ya implementada como challenger. No usar la PD para pricing ni provisiones sin recalibrar (C1). |
| F-03 | Media | La edad es input. Coste de quitarla: −0,021 de estabilidad. Con ella, AIR < 25 de 0,73 (umbral habitual de 4/5). | Decisión de cumplimiento normativo (C2). El challenger sin edad está registrado. |
| F-04 | Media | Calibración por sexo, que no es input: O/E 1,18 en hombres y 0,72 en mujeres en el OOT. La brecha no crece en la monitorización. | Mantener la vigilancia semanal de la brecha. Valorar una calibración por segmento si cumplimiento la admite. |
| F-05 | Media | Modelo final entrenado hasta la semana 66: las 25 semanas más recientes no entran. | Reentreno con todo el histórico etiquetado y nuevo calibrador en la ventana más reciente, antes del despliegue. |
| F-06 | Media | Retraso de etiqueta de meses: O/E y Gini semanales llegan tarde; solo PSI/CSI y el control de entrada son inmediatos. | Monitorización con indicadores tempranos (impago a 30/60 días) cuando haya datos. |
| F-07 | Baja | Política 80/10 sin ratificar por Riesgos. | Ratificación (C4). |
| F-08 | Baja | Monotonía: un bug de LightGBM obliga a usar `basic` (menos flexible). | Revisar al publicarse el fix (PR #7565 de LightGBM). Test que impide `advanced`. |
| F-09 | Baja | La API puntúa una solicitud en 0,6–0,8 s (medido con casos reales del test); las variables se reconstruyen desde los registros crudos con el pipeline de entrenamiento. | Suficiente para admisión online. Para lotes, usar el pipeline batch (mismo código). |
| F-10 | Baja | La reproducción desde cero coincide solo dentro de tolerancia: 1 variable en el umbral de R5 y Δ 0,0008 en la estabilidad OOT del champion. Causa: orden de filas no determinista (Polars en streaming y LightGBM). | Orden por `case_id` y LightGBM determinista (Trabajo futuro del README). Mientras tanto, `scripts/reproduce.py` compara con tolerancia. |

## 6. Plan de monitorización

Implementado en `credit_risk.monitoring` (ADR-010); informe semanal con `make evaluate`.

| Indicador | Frecuencia | Umbral WARNING / ALERT | Acción |
|---|---|---|---|
| Control de entrada: nulos por variable | Cada lote / petición | Fuera de tolerancia → error | No puntuar; escalar a datos |
| PSI del score | Semanal | 0,10 / 0,25 | Analizar la población |
| CSI de las 20 variables con más SHAP | Semanal | 0,10 / 0,25 | Analizar la variable y su fuente |
| Gini semanal frente a la referencia | Semanal, con retraso | −0,05 / −0,10 | Revisión del modelo |
| O/E global (efecto y significación) | Semanal, con retraso | 0,10 / 0,20 con \|z\| 2 / 3 | 4 semanas seguidas → recalibrar |
| O/E por sexo y edad, relativo a su nivel | Semanal, con retraso | Cambio de la brecha \|z\| 2 / 3 | Revisión de equidad |
| Challengers en sombra | Semanal | Regla de promoción (gobierno → evidencia → sombra) | Comité |

## 7. Firma

Validación: pendiente de la firma del comité. Este documento recoge la propuesta.
