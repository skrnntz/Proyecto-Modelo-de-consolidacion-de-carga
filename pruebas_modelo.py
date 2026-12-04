"""
Pruebas del modelo de consolidación de carga (Bin Packing con compatibilidad por etileno).

Mismo modelo en dos etapas (min vehículos, luego min costo), con verificador
independiente, heurística FFD y cota inferior de vehículos.
"""

import time
import csv
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

# 1. Productos y compatibilidad
# emisor + sensible = incompatibles; cualquier otra combinación es compatible.
CLASE = {
    "Manzanas": "emisor", "Peras": "emisor", "Tomates": "emisor", "Duraznos": "emisor",
    "Lechugas": "sensible", "Espinacas": "sensible", "Pepinos": "sensible", "Brócoli": "sensible",
    "Zanahorias": "neutro", "Papas": "neutro", "Cebollas": "neutro", "Zapallos": "neutro",
    "Melones": "emisor",  # fuera de los pools para no alterar los escenarios aleatorios
}

POOL_MIXTO = [p for p in CLASE if p != "Melones"]
POOL_VERANO = ["Tomates", "Duraznos", "Lechugas", "Pepinos", "Zanahorias", "Cebollas"]
POOL_OTONO = ["Manzanas", "Peras", "Espinacas", "Brócoli", "Zapallos", "Papas", "Zanahorias"]

# Escenarios estacionales adicionales (no incluidos en la Tabla 2)
INCLUIR_ESTACIONALES = False

# (capacidad kg, costo)
CATALOGO_VEHICULOS = [
    (300, 7000), (350, 10000), (400, 8000), (500, 10500),
    (600, 12000), (800, 15500), (1000, 19000),
]


def compatible(prod_a, prod_b):
    par = {CLASE[prod_a], CLASE[prod_b]}
    return 0 if par == {"emisor", "sensible"} else 1


def matriz_compatibilidad(cargas):
    n = len(cargas)
    a = np.ones((n, n), dtype=int)
    for k in range(n):
        for l in range(n):
            a[k, l] = compatible(cargas[k]["producto"], cargas[l]["producto"])
    return a

# 2. Modelo

def resolver(cargas, Q, c, compat, tiempo_limite=60):
    n_cargas, n_veh = len(cargas), len(Q)
    q = np.array([x["kg"] for x in cargas], dtype=float)
    Q = np.array(Q, dtype=float)
    c = np.array(c, dtype=float)

    def ix(k, j):
        return k * n_veh + j

    def iy(j):
        return n_cargas * n_veh + j

    nv = n_cargas * n_veh + n_veh
    bounds = Bounds(np.zeros(nv), np.ones(nv))
    integrality = np.ones(nv)

    filas, lo, hi = [], [], []

    def add(fila, a, b):
        filas.append(fila)
        lo.append(a)
        hi.append(b)

    # Cada carga a exactamente un vehículo
    for k in range(n_cargas):
        f = np.zeros(nv)
        for j in range(n_veh):
            f[ix(k, j)] = 1
        add(f, 1, 1)
    # Capacidad
    for j in range(n_veh):
        f = np.zeros(nv)
        for k in range(n_cargas):
            f[ix(k, j)] = q[k]
        f[iy(j)] = -Q[j]
        add(f, -np.inf, 0)
    # x[k,j] <= y[j]
    for k in range(n_cargas):
        for j in range(n_veh):
            f = np.zeros(nv)
            f[ix(k, j)] = 1
            f[iy(j)] = -1
            add(f, -np.inf, 0)
    # Incompatibilidad
    for k in range(n_cargas):
        for l in range(k + 1, n_cargas):
            if compat[k][l] == 0:
                for j in range(n_veh):
                    f = np.zeros(nv)
                    f[ix(k, j)] = 1
                    f[ix(l, j)] = 1
                    add(f, -np.inf, 1)

    A = np.array(filas)
    lo, hi = np.array(lo), np.array(hi)
    opciones = {"time_limit": tiempo_limite}
    t0 = time.time()

    # Etapa 1: minimizar vehículos
    o1 = np.zeros(nv)
    for j in range(n_veh):
        o1[iy(j)] = 1
    r1 = milp(c=o1, integrality=integrality, bounds=bounds,
              constraints=LinearConstraint(A, lo, hi), options=opciones)
    if r1.status != 0 and r1.x is None:
        return {"estado": "INVIABLE" if r1.status == 2 else f"SIN SOLUCIÓN ({r1.message})",
                "tiempo": time.time() - t0}
    estado = "ÓPTIMO" if r1.status == 0 else "LÍMITE DE TIEMPO"
    min_veh = round(sum(r1.x[iy(j)] for j in range(n_veh)))

    # Etapa 2: minimizar costo con el mínimo de vehículos fijo
    o2 = np.zeros(nv)
    fila_v = np.zeros(nv)
    for j in range(n_veh):
        o2[iy(j)] = c[j]
        fila_v[iy(j)] = 1
    r2 = milp(c=o2, integrality=integrality, bounds=bounds,
              constraints=LinearConstraint(np.vstack([A, fila_v]),
                                           np.append(lo, min_veh), np.append(hi, min_veh)),
              options=opciones)
    if r2.x is None:
        return {"estado": f"SIN SOLUCIÓN etapa 2 ({r2.message})", "tiempo": time.time() - t0}
    if r2.status != 0:
        estado = "LÍMITE DE TIEMPO"

    sol = r2.x
    asignacion = {}  # vehículo -> cargas
    for j in range(n_veh):
        if sol[iy(j)] > 0.5:
            asignacion[j] = [k for k in range(n_cargas) if sol[ix(k, j)] > 0.5]
    costo = sum(c[j] for j in asignacion)
    return {"estado": estado, "min_vehiculos": min_veh, "costo": costo,
            "asignacion": asignacion, "tiempo": time.time() - t0}

# 3. Verificador

def verificar(cargas, Q, c, compat, asignacion):
    errores = []
    vistos = [k for ks in asignacion.values() for k in ks]
    if sorted(vistos) != list(range(len(cargas))):
        errores.append("alguna carga sin asignar o repetida")
    for j, ks in asignacion.items():
        if sum(cargas[k]["kg"] for k in ks) > Q[j] + 1e-9:
            errores.append(f"vehículo {j+1} excede capacidad")
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                if compat[ks[a]][ks[b]] == 0:
                    errores.append(f"vehículo {j+1}: {cargas[ks[a]]['producto']} con {cargas[ks[b]]['producto']}")
    return errores

# 4. Heurística FFD

def ffd(cargas, Q, c, compat):
    orden = sorted(range(len(cargas)), key=lambda k: -cargas[k]["kg"])
    veh_orden = sorted(range(len(Q)), key=lambda j: -Q[j])
    asign = {}
    for k in orden:
        colocado = False
        for j in veh_orden:
            if j in asign:
                usado = sum(cargas[m]["kg"] for m in asign[j])
                if usado + cargas[k]["kg"] <= Q[j] and all(compat[k][m] for m in asign[j]):
                    asign[j].append(k)
                    colocado = True
                    break
        if not colocado:
            for j in veh_orden:
                if j not in asign and cargas[k]["kg"] <= Q[j]:
                    asign[j] = [k]
                    colocado = True
                    break
        if not colocado:
            return None
    return {"min_vehiculos": len(asign), "costo": sum(c[j] for j in asign), "asignacion": asign}


def cota_inferior_vehiculos(total_kg, Q):
    acum = 0
    for i, cap in enumerate(sorted(Q, reverse=True), start=1):
        acum += cap
        if acum >= total_kg:
            return i
    return None

# 5. Escenarios

def generar_escenario(nombre, n_agr, factor_carga, seed, pool=POOL_MIXTO,
                      prob_productos=(0.4, 0.4, 0.2), n_veh=None, sesgo_pool=None):
    """factor_carga = carga total / capacidad de la flota. Cada agricultor aporta 1-3 cargas."""
    rng = np.random.default_rng(seed)
    if n_veh is None:
        n_veh = max(3, round(0.7 * n_agr))
    idx = rng.integers(0, len(CATALOGO_VEHICULOS), n_veh)
    Q = [CATALOGO_VEHICULOS[i][0] for i in idx]
    c = [CATALOGO_VEHICULOS[i][1] for i in idx]

    cargas = []
    for a in range(1, n_agr + 1):
        n_prod = rng.choice([1, 2, 3], p=prob_productos)
        prods = rng.choice(pool, size=min(n_prod, len(pool)), replace=False,
                           p=sesgo_pool)
        for p in prods:
            cargas.append({"agricultor": a, "producto": str(p), "kg": 0})

    crudo = rng.uniform(0.5, 1.5, len(cargas))
    objetivo = factor_carga * sum(Q)
    kg = np.maximum(20, np.round(crudo / crudo.sum() * objetivo / 10) * 10)
    for carga, v in zip(cargas, kg):
        carga["kg"] = int(min(v, max(Q)))
    return {"nombre": nombre, "cargas": cargas, "Q": Q, "c": c, "n_agr": n_agr,
            "factor_objetivo": factor_carga}


def escenarios():
    lista = []
    # Caso base
    lista.append({
        "nombre": "E0 Caso base",
        "cargas": [
            {"agricultor": 1, "producto": "Manzanas", "kg": 200},
            {"agricultor": 1, "producto": "Lechugas", "kg": 100},
            {"agricultor": 2, "producto": "Tomates", "kg": 180},
            {"agricultor": 3, "producto": "Zanahorias", "kg": 150},
        ],
        "Q": [350, 400, 300], "c": [10000, 8000, 7000], "n_agr": 3, "factor_objetivo": None})

    # Tamaño del grupo x nivel de carga
    niveles = [("bajo", 0.35), ("promedio", 0.60), ("alto", 0.85)]
    tamanos = [5, 10, 15]
    n = 1
    for t in tamanos:
        for nom, f in niveles:
            lista.append(generar_escenario(f"E{n} {t} agr. / carga {nom}", t, f, seed=100 * t + round(f * 100)))
            n += 1

    if INCLUIR_ESTACIONALES:
        lista.append(generar_escenario(f"E{n} Verano 12 agr. (tomate, durazno, lechuga...)", 12, 0.60,
                                       seed=2024, pool=POOL_VERANO)); n += 1
        lista.append(generar_escenario(f"E{n} Otoño 15 agr. (manzana, pera, zapallo...)", 15, 0.70,
                                       seed=2025, pool=POOL_OTONO)); n += 1

    # Pruebas de estrés
    pool_conf = ["Manzanas", "Peras", "Tomates", "Lechugas", "Espinacas", "Pepinos"]
    lista.append(generar_escenario("S1 Alta incompatibilidad (10 agr.)", 10, 0.55, seed=77, pool=pool_conf))
    lista.append(generar_escenario("S2 Capacidad ajustada 12 agr. (factor 0.92)", 12, 0.92, seed=88))
    # Una carga no cabe en ningún vehículo
    s = generar_escenario("S3 Carga mayor a todo vehículo", 6, 0.40, seed=55, n_veh=4)
    s["cargas"][0]["kg"] = int(max(s["Q"]) + 200)
    lista.append(s)
    # Flota insuficiente
    s = generar_escenario("S4 Flota insuficiente", 8, 0.40, seed=66, n_veh=3)
    for carga in s["cargas"]:
        carga["kg"] = int(min(carga["kg"] * 3, max(s["Q"])))
    lista.append(s)
    return lista

# 6. Ejecución

def ejecutar(esc, detalle=False):
    cargas, Q, c = esc["cargas"], esc["Q"], esc["c"]
    compat = matriz_compatibilidad(cargas)
    total = sum(x["kg"] for x in cargas)
    n_inc = int((np.triu(compat == 0, 1)).sum())
    n_pares = len(cargas) * (len(cargas) - 1) // 2
    lb = cota_inferior_vehiculos(total, Q)
    res = resolver(cargas, Q, c, compat)
    fila = {
        "Escenario": esc["nombre"], "Agricultores": esc["n_agr"], "Cargas": len(cargas),
        "kg totales": total, "kg prom/carga": round(total / len(cargas)),
        "Flota (veh.)": len(Q), "Cap. flota kg": sum(Q),
        "Factor carga": round(total / sum(Q), 2), "% pares incomp.": round(100 * n_inc / max(n_pares, 1)),
        "Cota inf. veh.": lb, "Estado": res["estado"],
    }
    if "asignacion" in res:
        err = verificar(cargas, Q, c, compat, res["asignacion"])
        h = ffd(cargas, Q, c, compat)
        usados = res["min_vehiculos"]
        # Carga total / capacidad de los vehículos seleccionados
        util = total / sum(Q[j] for j in res["asignacion"])
        fila.update({
            "Veh. usados": usados, "Costo": int(res["costo"]),
            "Utilización prom.": f"{100*util:.0f}%",
            "FFD veh.": h["min_vehiculos"] if h else "falla", "FFD costo": int(h["costo"]) if h else "falla",
            "Sin consolidar (veh.)": esc["n_agr"],
            "Mejor que FFD": ("sí" if h is None or (usados, res["costo"]) < (h["min_vehiculos"], h["costo"])
                              else "igual"),
            "Verificación": "OK" if not err else "; ".join(err),
            "Tiempo (s)": round(res["tiempo"], 2),
        })
        if detalle:
            print(f"\n--- {esc['nombre']} ---")
            for j, ks in res["asignacion"].items():
                carga_j = sum(cargas[k]["kg"] for k in ks)
                desc = ", ".join(f"A{cargas[k]['agricultor']}:{cargas[k]['producto']} {cargas[k]['kg']}kg" for k in ks)
                print(f"  Veh.{j+1} (Q={Q[j]}, ${c[j]}): {carga_j} kg ({100*carga_j/Q[j]:.0f}%) -> {desc}")
    else:
        fila.update({"Tiempo (s)": round(res["tiempo"], 2)})
    return fila


if __name__ == "__main__":
    filas = []
    for esc in escenarios():
        filas.append(ejecutar(esc, detalle=esc["nombre"].split()[0] in {"E0", "E5", "E9"}))
    print("\n================ RESUMEN ================")
    for f in filas:
        print(f)
    fact = [f for f in filas if "Veh. usados" in f]
    mejores = sum(1 for f in fact if f["Mejor que FFD"] == "sí")
    print(f"\nEl modelo mejora a FFD en {mejores} de {len(fact)} escenarios factibles "
          f"(iguala en {len(fact) - mejores}); inviables detectados: "
          f"{sum(1 for f in filas if f['Estado'] == 'INVIABLE')}.")
    campos = []
    for f in filas:
        for k in f:
            if k not in campos:
                campos.append(k)
    with open("resultados_pruebas.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)