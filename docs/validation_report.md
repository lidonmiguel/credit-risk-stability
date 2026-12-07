# Informe de validación independiente

> Escribe esta sección como si fueras el equipo de validación revisando el modelo de otro.
> Es lo que más diferencia este proyecto de un notebook de Kaggle.

## 1. Resumen ejecutivo
Conclusión: **Apto / Apto con condiciones / No apto** y por qué, en 5 líneas.

## 2. Revisión de datos
- [ ] No hay fuga temporal (registros posteriores a `date_decision` excluidos).
- [ ] Representatividad: distribución de variables clave desarrollo vs. OOT (CSI).
- [ ] Tratamiento de nulos documentado y justificado.

## 3. Revisión conceptual
- [ ] Las restricciones de monotonía tienen sentido de negocio.
- [ ] Variables protegidas excluidas como input.
- [ ] Elección de la definición de impago y del horizonte.

## 4. Pruebas cuantitativas
- [ ] Discriminación: Gini OOF vs. OOT (caída tolerable < 5 pp).
- [ ] Estabilidad: pendiente del Gini semanal y métrica oficial.
- [ ] Calibración: test de Hosmer–Lemeshow / binomial por bandas de rating, ECE.
- [ ] Benchmark: champion vs. scorecard challenger.
- [ ] Sensibilidad: impacto de eliminar las 5 variables más importantes.

## 5. Hallazgos
| ID | Severidad | Hallazgo | Recomendación |
|---|---|---|---|
| F-01 | Media | … | … |

## 6. Plan de monitorización
Indicadores, frecuencia, umbrales y acciones (ver `monitoring/drift_report.py`).
