"""
Pruebas del modelo de consolidación de carga (Bin Packing con compatibilidad por etileno)
INF 226 - Módulo Integrador de Ciencias Básicas

El modelo es el MISMO del código original (variables x[k,j], y[j]; restricciones 1-4;
dos etapas: min vehículos -> min costo), encapsulado en una función para poder
ejecutarlo con muchos conjuntos de datos.

Además se incluyen:
  - verificar():  comprobación independiente de que la solución cumple todas las restricciones
  - ffd():        heurística First Fit Decreasing con compatibilidad, como punto de comparación
  - cota inferior de vehículos (k mínimo tal que la suma de las k mayores capacidades >= carga total)
  - línea base "sin consolidación" (un vehículo por agricultor)
"""

import time
import math
import csv
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

# ======================================================================
# 1. CATÁLOGO DE PRODUCTOS Y COMPATIBILIDAD POR ETILENO
# ======================================================================
# emisor   : libera etileno (acelera maduración de otros)
# sensible : se deteriora con etileno
# neutro   : sin restricción (criterio igual al de la matriz original del proyecto)
# Regla: emisor + sensible = incompatibles; cualquier otra combinación = compatible.
# Esta matriz reproduce exactamente la matriz 4x4 del código original.
CLASE = {
    "Manzanas": "emisor", "Peras": "emisor", "Tomates": "emisor", "Duraznos": "emisor",
    "Lechugas": "sensible", "Espinacas": "sensible", "Pepinos": "sensible", "Brócoli": "sensible",
    "Zanahorias": "neutro", "Papas": "neutro", "Cebollas": "neutro", "Zapallos": "neutro",
}

POOL_MIXTO = list(CLASE.keys())
POOL_VERANO = ["Tomates", "Duraznos", "Lechugas", "Pepinos", "Zanahorias", "Cebollas"]
POOL_OTONO = ["Manzanas", "Peras", "Espinacas", "Brócoli", "Zapallos", "Papas", "Zanahorias"]

# Vehículos personales convencionales: (capacidad kg, costo de uso en $ referenciales)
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


# ======================================================================
# 2. MODELO (idéntico al del proyecto, encapsulado)
# ======================================================================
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

    # R1: cada carga a exactamente un vehículo
    for k in range(n_cargas):
        f = np.zeros(nv)
        for j in range(n_veh):
            f[ix(k, j)] = 1
        add(f, 1, 1)
    # R2: capacidad
    for j in range(n_veh):
        f = np.zeros(nv)
        for k in range(n_cargas):
            f[ix(k, j)] = q[k]
        f[iy(j)] = -Q[j]
        add(f, -np.inf, 0)
    # R3: no asignar a vehículos no utilizados
    for k in range(n_cargas):
        for j in range(n_veh):
            f = np.zeros(nv)
            f[ix(k, j)] = 1
            f[iy(j)] = -1
            add(f, -np.inf, 0)
    # R4: incompatibilidad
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

    # Etapa 1: min vehículos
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

    # Etapa 2: min costo con vehículos fijos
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
    asignacion = {}  # vehículo -> lista de cargas
    for j in range(n_veh):
        if sol[iy(j)] > 0.5:
            asignacion[j] = [k for k in range(n_cargas) if sol[ix(k, j)] > 0.5]
    costo = sum(c[j] for j in asignacion)
    return {"estado": estado, "min_vehiculos": min_veh, "costo": costo,
            "asignacion": asignacion, "tiempo": time.time() - t0}


# ======================================================================
# 3. VERIFICADOR INDEPENDIENTE
# ======================================================================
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


# ======================================================================
# 4. HEURÍSTICA DE COMPARACIÓN (First Fit Decreasing con compatibilidad)
# ======================================================================
def ffd(cargas, Q, c, compat):
    orden = sorted(range(len(cargas)), key=lambda k: -cargas[k]["kg"])
    veh_orden = sorted(range(len(Q)), key=lambda j: -Q[j])  # abre primero los más grandes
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


# ======================================================================
# 5. GENERACIÓN DE ESCENARIOS
# ======================================================================
def generar_escenario(nombre, n_agr, factor_carga, seed, pool=POOL_MIXTO,
                      prob_productos=(0.4, 0.4, 0.2), n_veh=None, sesgo_pool=None):
    """
    n_agr        : número de agricultores (<= 15)
    factor_carga : carga total / capacidad total de la flota (0.35 bajo, 0.60 promedio, 0.85 alto)
    Cada agricultor genera 1-3 cargas (una por producto distinto). Los kg se reparten de modo
    que el total sea factor_carga * capacidad_flota, con redondeo a 10 kg y mínimo 20 kg.
    """
    rng = np.random.default_rng(seed)
    if n_veh is None:
        n_veh = max(3, round(0.7 * n_agr))  # no todos los agricultores aportan un vehículo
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
    # 0. Caso del proyecto (datos originales del código)
    lista.append({
        "nombre": "E0 Caso base (código original)",
        "cargas": [
            {"agricultor": 1, "producto": "Manzanas", "kg": 200},
            {"agricultor": 1, "producto": "Lechugas", "kg": 100},
            {"agricultor": 2, "producto": "Tomates", "kg": 180},
            {"agricultor": 3, "producto": "Zanahorias", "kg": 150},
        ],
        "Q": [350, 400, 300], "c": [10000, 8000, 7000], "n_agr": 3, "factor_objetivo": None})

    # Malla: tamaño del grupo x nivel de carga
    niveles = [("bajo", 0.35), ("promedio", 0.60), ("alto", 0.85)]
    tamanos = [5, 10, 15]
    n = 1
    for t in tamanos:
        for nom, f in niveles:
            lista.append(generar_escenario(f"E{n} {t} agr. / carga {nom}", t, f, seed=100 * t + int(f * 100)))
            n += 1

    # Escenarios territoriales/estacionales (productos típicos de la temporada)
    lista.append(generar_escenario(f"E{n} Verano 12 agr. (tomate, durazno, lechuga...)", 12, 0.60,
                                   seed=2024, pool=POOL_VERANO)); n += 1
    lista.append(generar_escenario(f"E{n} Otoño 15 agr. (manzana, pera, zapallo...)", 15, 0.70,
                                   seed=2025, pool=POOL_OTONO)); n += 1

    # Pruebas de estrés
    # Alta incompatibilidad: solo emisores y sensibles
    pool_conf = ["Manzanas", "Peras", "Tomates", "Lechugas", "Espinacas", "Pepinos"]
    s = generar_escenario(f"S1 Alta incompatibilidad (10 agr.)", 10, 0.55, seed=77, pool=pool_conf)
    lista.append(s)
    # Capacidad muy ajustada
    lista.append(generar_escenario(f"S2 Capacidad ajustada 12 agr. (factor 0.92)", 12, 0.92, seed=88))
    # Carga individual que no cabe en ningún vehículo
    s = generar_escenario(f"S3 Carga mayor a todo vehículo", 6, 0.40, seed=55, n_veh=4)
    s["cargas"][0]["kg"] = int(max(s["Q"]) + 200)
    lista.append(s)
    # Flota insuficiente
    s = generar_escenario(f"S4 Flota insuficiente", 8, 0.40, seed=66, n_veh=3)
    for carga in s["cargas"]:
        carga["kg"] = int(min(carga["kg"] * 3, max(s["Q"])))
    lista.append(s)
    return lista


# ======================================================================
# 6. EJECUCIÓN
# ======================================================================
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
        util = np.mean([sum(cargas[k]["kg"] for k in ks) / Q[j] for j, ks in res["asignacion"].items()])
        fila.update({
            "Veh. usados": usados, "Costo": int(res["costo"]),
            "Utilización prom.": f"{100*util:.0f}%",
            "FFD veh.": h["min_vehiculos"] if h else "falla", "FFD costo": int(h["costo"]) if h else "falla",
            "Sin consolidar (veh.)": esc["n_agr"],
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
        filas.append(ejecutar(esc, detalle=("E0" in esc["nombre"] or "E5" in esc["nombre"] or "E9" in esc["nombre"])))
    print("\n================ RESUMEN ================")
    for f in filas:
        print(f)
    campos = []
    for f in filas:
        for k in f:
            if k not in campos:
                campos.append(k)
    with open("resultados_pruebas.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)