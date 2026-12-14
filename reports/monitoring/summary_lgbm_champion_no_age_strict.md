# Monitorización semanal · `lgbm_champion_no_age_strict`

Referencia: semanas 69–76 (ventana de calibración). Semanas evaluadas: 15. Estado global: 1 OK, 9 WARNING, 5 ALERT.

## Semanas

| week | status | score_psi | csi_max | gini | oe | oe_M | oe_F | sex_gap | age_worst_band | age_worst_oe | age_worst_oe_rel |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 77 | WARNING | 0.002 | 0.069 | 0.649 | 1.045 | 1.247 | 0.945 | 1.319 | 55-64 | 1.061 | 1.561 |
| 78 | OK | 0.016 | 0.087 | 0.691 | 1.064 | 1.524 | 0.791 | 1.926 | 55-64 | 0.952 | 1.376 |
| 79 | WARNING | 0.004 | 0.100 | 0.679 | 0.900 | 1.119 | 0.773 | 1.448 | 55-64 | 0.934 | 1.597 |
| 80 | WARNING | 0.005 | 0.080 | 0.631 | 0.798 | 1.023 | 0.683 | 1.497 | 55-64 | 0.729 | 1.406 |
| 81 | WARNING | 0.012 | 0.080 | 0.658 | 1.118 | 1.579 | 0.890 | 1.774 | 65+ | 1.294 | 1.723 |
| 82 | WARNING | 0.014 | 0.073 | 0.599 | 0.852 | 1.091 | 0.711 | 1.535 | 45-54 | 0.320 | 0.402 |
| 83 | WARNING | 0.010 | 0.080 | 0.620 | 0.858 | 1.247 | 0.669 | 1.864 | <25 | 2.645 | 1.643 |
| 84 | WARNING | 0.003 | 0.067 | 0.621 | 0.938 | 1.313 | 0.736 | 1.785 | 45-54 | 1.185 | 1.350 |
| 85 | WARNING | 0.004 | 0.083 | 0.679 | 0.840 | 1.018 | 0.750 | 1.357 | 55-64 | 0.716 | 1.310 |
| 86 | ALERT | 0.003 | 0.194 | 0.735 | 0.754 | 1.047 | 0.613 | 1.708 | 65+ | 0.763 | 1.507 |
| 87 | WARNING | 0.003 | 0.216 | 0.680 | 0.813 | 1.194 | 0.606 | 1.970 | <25 | 2.058 | 1.349 |
| 88 | ALERT | 0.002 | 0.237 | 0.698 | 0.759 | 1.075 | 0.600 | 1.792 | 65+ | 0.718 | 1.410 |
| 89 | ALERT | 0.006 | 0.292 | 0.660 | 0.891 | 1.158 | 0.753 | 1.538 | 65+ | 0.779 | 1.302 |
| 90 | ALERT | 0.014 | 0.265 | 0.636 | 1.010 | 1.422 | 0.781 | 1.820 | <25 | 2.300 | 1.216 |
| 91 | ALERT | 0.004 | 0.486 | 0.689 | 0.921 | 1.244 | 0.747 | 1.666 | 65+ | 0.788 | 1.275 |

## Señales en WARNING/ALERT (nº de semanas)

| señal | ALERT | WARNING |
|---|---|---|
| age_oe_status | 0 | 9 |
| csi_status | 3 | 3 |
| oe_status | 2 | 5 |
| sex_oe_status | 0 | 2 |

## Recalibración: fijo frente a ventana móvil (OOT completo)

| n | default_rate | oe_fijo | ece_fijo | status_fijo | oe_movil_lag0 | ece_movil_lag0 | status_movil_lag0 | oe_movil_lag4 | ece_movil_lag4 | status_movil_lag4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 159461 | 0.021 | 0.888 | 0.003 | WARNING | 0.965 | 0.001 | OK | 0.911 | 0.002 | OK |
