"""Prueba de integración de la API desplegada (la usa CI contra el contenedor Docker).

    python scripts/smoke_api.py --url http://localhost:8000 --request demo/request.json

Comprueba, contra el servicio real (HTTP, no TestClient):

- ``/health`` responde y declara modelo, alias y versión del registro;
- ``/score`` con una petición válida → PD en [0, 1], score, decisión coherente con los cortes
  y motivos que suben el riesgo;
- la misma petición dos veces → la misma respuesta (determinista);
- una columna desconocida → 422 ``contract``; sin las tablas obligatorias → 422
  ``input_out_of_profile``.

Solo usa la biblioteca estándar: corre en cualquier runner sin instalar nada.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import urllib.error
import urllib.request


def call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_ready(url: str, timeout: float) -> dict:
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        try:
            code, body = call(f"{url}/health")
            if code == 200:
                return body
            last = body
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            last = str(e)
        time.sleep(2)
    raise SystemExit(f"la API no arrancó en {timeout:.0f} s: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--request", required=True)
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args()
    with open(a.request, encoding="utf-8") as f:
        req = json.load(f)
    failures = []

    def check(cond: bool, msg: str) -> None:
        print(("OK   " if cond else "FAIL ") + msg)
        if not cond:
            failures.append(msg)

    health = wait_ready(a.url, a.timeout)
    m = health["model"]
    check(m["alias"] == "champion" and m["version"], f"/health: {m}")

    code, r1 = call(f"{a.url}/score", req)
    check(code == 200, f"/score válido → {code}")
    if code == 200:
        c = r1["cutoffs"]
        expected = ("aprobar" if r1["pd"] <= c["approve_max_pd"]
                    else "denegar" if r1["pd"] > c["decline_min_pd"] else "revisar")  # fmt: skip
        check(0 <= r1["pd"] <= 1, f"PD {r1['pd']:.4f} en [0, 1]; score {r1['score']:.1f}")
        check(r1["decision"] == expected, f"decisión {r1['decision']} coherente con los cortes")
        check(all(x["shap"] > 0 for x in r1["reasons"]), f"{len(r1['reasons'])} motivos > 0")
        check(r1["model"] == m, "la respuesta identifica el mismo modelo que /health")
        _, r2 = call(f"{a.url}/score", req)
        same = {k: v for k, v in r2.items() if k != "timings_ms"}
        check(same == {k: v for k, v in r1.items() if k != "timings_ms"}, "determinista")
        print(f"     latencia: {r1['timings_ms']}")

    bad = copy.deepcopy(req)
    first = next(iter(bad["tables"]))
    bad["tables"][first][0]["no_existe_123X"] = 1
    code, body = call(f"{a.url}/score", bad)
    check(code == 422 and body["detail"]["type"] == "contract", f"columna desconocida → {code}")

    empty = {**copy.deepcopy(req), "tables": {}}
    code, body = call(f"{a.url}/score", empty)
    check(
        code == 422 and body["detail"]["type"] == "input_out_of_profile",
        f"sin tablas obligatorias → {code}",
    )
    if failures:
        sys.exit(f"{len(failures)} comprobaciones fallidas")
    print("prueba de integración superada")


if __name__ == "__main__":
    main()
