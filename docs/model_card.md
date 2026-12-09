# Model Card — Credit Risk PD Model

> Plantilla inspirada en *Model Cards for Model Reporting* (Mitchell et al., 2019) y en la
> documentación habitual de validación de modelos de riesgo. Rellénala en la semana 6.

## 1. Detalles del modelo
- **Nombre / versión:** `credit-risk-pd` vX.Y (MLflow run id: …)
- **Tipo:** LightGBM con restricciones de monotonía + calibración isotónica
- **Challenger:** Scorecard WoE + regresión logística
- **Fecha de entrenamiento:** …
- **Responsable:** …

## 2. Uso previsto
- **Uso:** estimar la probabilidad de impago (PD) de solicitudes de crédito al consumo para apoyar la decisión de concesión.
- **Usuarios:** analistas de riesgos, motor de decisión automática con revisión humana en zona gris.
- **Fuera de alcance:** fijación de precios, límites de tarjeta, clientes empresa.

## 3. Datos
- **Fuente:** Home Credit – Credit Risk Model Stability (Kaggle).
- **Periodo de desarrollo:** semanas 0–76 (entrenamiento desde la semana 10, `train_from_week`
  de ADR-006) · **Out-of-time:** semanas 77–91.
- **Ventana de calibración:** semanas 69–76 del desarrollo (post-COVID, ADR-004/005 D4).
- **Definición de impago:** `target = 1` según la competición.
- **Tasa de impago:** 3,26 % en el desarrollo y 2,14 % en el OOT (cambio de prior post-COVID).
- **Tratamiento de nulos, outliers y fuga temporal:** …

## 4. Métricas
| Conjunto | AUC | Gini | Gini estabilidad | KS | ECE | Brier |
|---|---|---|---|---|---|---|
| Desarrollo (OOF) | | | | | | |
| Out-of-time | | | | | | |
| Kaggle private LB | | | — | — | — | — |

Incluir: gráfico de Gini semanal, curva de calibración, distribución de score por clase.

## 5. Explicabilidad
- Top 15 variables por importancia SHAP media.
- Ejemplos de reason codes para 3 solicitudes denegadas.
- Verificación de que las restricciones de monotonía se cumplen (gráficos PDP/ICE).

## 6. Equidad
Resultados de `evaluation/fairness.py` por grupos (edad, género, tipo de ingresos):
tasa de aprobación, adverse impact ratio, bad-approved y good-rejected rates.

## 7. Estabilidad y monitorización
- PSI del score: umbrales 0.10 (warning) y 0.25 (alert).
- CSI de las 20 variables principales.
- Política de reentrenamiento propuesta: …

## 8. Limitaciones y riesgos
- Variables anonimizadas: interpretación de negocio limitada.
- Datos de un único proveedor y periodo; posible sesgo de selección (solo solicitudes aceptadas → *reject inference* no abordada).
- **Supuesto sobre Hacienda (ADR-005):** la fecha de respuesta del registro fiscal (siempre
  `date_decision` + 14 días) se trata como sello de extracción, no como el momento en que los datos
  están disponibles. `tax_registry_b_1` y `tax_registry_c_1` se filtran por su propia fecha de
  evento, pero `tax_registry_a_1` no tiene ninguna y se usa entera. Si en producción los datos de
  Hacienda llegan después de la decisión, el modelo usaría información no disponible. Mitigación:
  ablación con y sin `tax_registry_*` (semana 3) y confirmación con el propietario de los datos.
- **Política anti-fuga `strict`:** el modelo solo ve lo conocido en `date_decision`. El Gini
  publicado en Kaggle (modo `competition`, con la ventana de extracción de +14 días) no es
  comparable con el de este modelo.
- **Selección de variables (ADR-006):** de momento solo variables estáticas (72 en el
  scorecard, 84 en el GBDT). Los agregados del buró y de profundidad están pendientes de su
  propia evaluación de estabilidad.
- **Prueba de fuga por desfase de extracción sin poder concluyente:** las sospechosas se conservan
  marcadas, pendientes de ablación.
- **Fuentes que aparecen a mitad del periodo:** se entrena desde la semana 10, y las que aparecen
  después de la semana 15 se excluyen (por ejemplo `contractssum_5085716L`).

## 9. Consideraciones regulatorias
El scoring de solvencia de personas físicas se considera un sistema de alto riesgo en el AI Act
europeo. Este proyecto documenta explicabilidad, calibración, equidad y monitorización como
ejercicio, sin pretender cumplimiento formal.
