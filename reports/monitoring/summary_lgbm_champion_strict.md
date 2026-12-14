# Monitorización semanal · `lgbm_champion_strict`

Referencia: semanas 69–76 (ventana de calibración). Semanas evaluadas: 15. Estado global: 2 OK, 11 WARNING, 2 ALERT.

## Semanas

| week | status | score_psi | csi_max | gini | oe | oe_M | oe_F | sex_gap | age_worst_band | age_worst_oe | age_worst_oe_rel |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 77 | WARNING | 0.001 | 0.069 | 0.657 | 1.061 | 1.239 | 0.970 | 1.278 | 55-64 | 1.262 | 1.552 |
| 78 | OK | 0.014 | 0.087 | 0.705 | 1.076 | 1.514 | 0.808 | 1.874 | 55-64 | 1.160 | 1.408 |
| 79 | WARNING | 0.003 | 0.100 | 0.695 | 0.909 | 1.126 | 0.782 | 1.439 | 55-64 | 1.108 | 1.591 |
| 80 | WARNING | 0.004 | 0.080 | 0.651 | 0.805 | 1.031 | 0.689 | 1.496 | 55-64 | 0.866 | 1.405 |
| 81 | WARNING | 0.011 | 0.080 | 0.672 | 1.127 | 1.568 | 0.903 | 1.736 | 65+ | 1.423 | 1.674 |
| 82 | WARNING | 0.015 | 0.073 | 0.610 | 0.855 | 1.083 | 0.718 | 1.508 | 45-54 | 0.318 | 0.396 |
| 83 | WARNING | 0.010 | 0.051 | 0.656 | 0.858 | 1.232 | 0.674 | 1.828 | <25 | 2.128 | 1.702 |
| 84 | OK | 0.003 | 0.047 | 0.653 | 0.943 | 1.299 | 0.746 | 1.741 | <25 | 1.881 | 1.368 |
| 85 | WARNING | 0.004 | 0.060 | 0.706 | 0.837 | 0.998 | 0.754 | 1.323 | 55-64 | 0.834 | 1.301 |
| 86 | ALERT | 0.002 | 0.078 | 0.756 | 0.742 | 1.017 | 0.607 | 1.676 | 65+ | 0.846 | 1.511 |
| 87 | WARNING | 0.001 | 0.067 | 0.703 | 0.803 | 1.167 | 0.603 | 1.935 | <25 | 1.561 | 1.333 |
| 88 | ALERT | 0.002 | 0.096 | 0.715 | 0.754 | 1.052 | 0.600 | 1.754 | 65+ | 0.804 | 1.415 |
| 89 | WARNING | 0.007 | 0.104 | 0.685 | 0.874 | 1.126 | 0.741 | 1.519 | 65+ | 0.845 | 1.282 |
| 90 | WARNING | 0.017 | 0.114 | 0.656 | 0.992 | 1.370 | 0.775 | 1.767 | 65+ | 0.915 | 1.223 |
| 91 | WARNING | 0.006 | 0.112 | 0.720 | 0.892 | 1.186 | 0.731 | 1.624 | 65+ | 0.864 | 1.283 |

## Señales en WARNING/ALERT (nº de semanas)

| señal | ALERT | WARNING |
|---|---|---|
| age_oe_status | 0 | 8 |
| csi_status | 0 | 3 |
| gini_status | 0 | 1 |
| oe_status | 2 | 5 |
| sex_oe_status | 0 | 2 |

## Recalibración: fijo frente a ventana móvil (OOT completo)

| n | default_rate | oe_fijo | ece_fijo | status_fijo | oe_movil_lag0 | ece_movil_lag0 | status_movil_lag0 | oe_movil_lag4 | ece_movil_lag4 | status_movil_lag4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 159461 | 0.021 | 0.881 | 0.003 | WARNING | 0.957 | 0.001 | OK | 0.901 | 0.002 | OK |
