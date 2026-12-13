"""Tramos de una variable numérica, comunes a la WoE (scorecard) y al PSI (estabilidad).

Una sola definición de "tramo" para todo el proyecto: si la WoE y el PSI tramearan distinto,
una variable podría ser estable para el PSI y tener una WoE construida sobre tramos que el PSI
nunca vigila (o al revés).

Reglas, sobre los valores informados de la referencia (``fit_bins``):

- **Masas puntuales:** cada valor con ≥ 1/``n_bins`` de los casos tiene su propio tramo. Un
  recuento con un 90 % de ceros deja el 0 aparte: con deciles, el 0 y los positivos compartían
  tramo (el PSI daba 0 ante un desplazamiento hacia positivos, y la WoE no podía separar
  "ninguno" de "alguno").
- **Parte continua restante:** cuantiles de los valores que no son masa, con ``n_bins`` − nº de
  masas tramos.
- **Baja cardinalidad** (≤ ``n_bins`` valores distintos): un tramo por valor y uno para "otro
  valor" no visto en la referencia (categórico).
- El nulo va siempre a un tramo propio, el último (``n_value``).

Índices de los tramos con valor: primero las masas (en orden de valor), después la parte
continua (u "otro"). Para recorrerlos en orden de valor (WoE monótona), ``order()`` los ordena
por su representante: el valor de la masa, o la mediana de la referencia dentro del tramo
continuo. Un tramo continuo puede tener valores a ambos lados de una masa; su representante lo
sitúa donde está la mayoría de sus casos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bins:
    masses: np.ndarray  # valores con tramo propio, ordenados
    edges: np.ndarray  # cortes interiores de la parte continua
    reps: np.ndarray  # representante de cada tramo con valor (NaN si está vacío)

    @property
    def n_value(self) -> int:
        """Tramos con valor: masas + continuos (o el tramo "otro valor")."""
        return len(self.masses) + len(self.edges) + 1

    @property
    def n_total(self) -> int:
        """Tramos con valor + el tramo nulo."""
        return self.n_value + 1

    def assign(self, values: np.ndarray) -> np.ndarray:
        """Índice de tramo de cada valor; el nulo va a ``n_value``."""
        values = np.asarray(values, dtype=float)
        nan = np.isnan(values)
        idx = len(self.masses) + np.searchsorted(self.edges, values, side="right")
        if len(self.masses):
            pos = np.searchsorted(self.masses, values)
            hit = (pos < len(self.masses)) & ~nan
            hit[hit] = self.masses[pos[hit]] == values[hit]
            idx[hit] = pos[hit]
        idx[nan] = self.n_value
        return idx.astype(np.int64)

    def order(self) -> np.ndarray:
        """Tramos con valor en orden de valor; los vacíos (sin representante) al final."""
        return np.argsort(self.reps, kind="stable")


def fit_bins(ref: np.ndarray, n_bins: int) -> Bins:
    """Tramos definidos sobre los valores de referencia (los nulos se ignoran)."""
    ref = np.asarray(ref, dtype=float)
    ref = ref[~np.isnan(ref)]
    if len(ref) == 0:
        return Bins(np.array([]), np.array([]), np.array([np.nan]))
    uniq, counts = np.unique(ref, return_counts=True)
    if len(uniq) <= n_bins:
        masses, rest = uniq, np.array([])
    else:
        masses = uniq[counts >= len(ref) / n_bins]
        rest = ref[~np.isin(ref, masses)]
    n_cont = max(n_bins - len(masses), 1)
    if len(rest):
        edges = np.unique(np.quantile(rest, np.linspace(0, 1, n_cont + 1)[1:-1]))
    else:
        edges = np.array([])
    cont = np.searchsorted(edges, rest, side="right")
    reps = [*masses]
    for j in range(len(edges) + 1):
        inside = rest[cont == j]
        reps.append(float(np.median(inside)) if len(inside) else np.nan)
    return Bins(masses, edges, np.array(reps, dtype=float))
