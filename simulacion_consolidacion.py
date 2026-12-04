
"""
Modelo de Bin Packing con compatibilidad por etileno, en dos etapas:
min vehículos, luego min costo. Requiere numpy y scipy.
Pesos, capacidades y costos son supuestos sintéticos.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

VEHICULOS = [
    {"id": "V1", "capacidad": 500, "costo": 10},
    {"id": "V2", "capacidad": 700, "costo": 12},
    {"id": "V3", "capacidad": 800, "costo": 14},
    {"id": "V4", "capacidad": 1000, "costo": 17},
    {"id": "V5", "capacidad": 1200, "costo": 20},
]

# (agricultor, producto, kg)
ESCENARIOS = {
    "Pequeño": [
        ("F1", "manzana", 220), ("F1", "lechuga", 100),
        ("F2", "tomate", 180), ("F3", "lechuga", 160),
        ("F4", "melon", 210), ("F4", "tomate", 120),
    ],
    "Mediano": [
        ("F1", "manzana", 300), ("F1", "lechuga", 180),
        ("F2", "tomate", 250), ("F2", "lechuga", 170),
        ("F3", "melon", 280), ("F3", "tomate", 220),
        ("F4", "lechuga", 200), ("F5", "manzana", 260),
        ("F5", "lechuga", 120),
    ],
    "Grande": [
        ("F1", "manzana", 350), ("F1", "lechuga", 200),
        ("F2", "tomate", 300), ("F2", "lechuga", 250),
        ("F3", "melon", 400), ("F3", "lechuga", 250),
        ("F4", "tomate", 250), ("F4", "lechuga", 250),
        ("F5", "manzana", 300), ("F5", "lechuga", 300),
        ("F6", "tomate", 250), ("F6", "lechuga", 250),
    ],
}

EMISORES = {"manzana", "melon", "tomate"}
SENSIBLES = {"lechuga"}


def incompatibles(producto_a, producto_b):
    return ((producto_a in EMISORES and producto_b in SENSIBLES) or
            (producto_b in EMISORES and producto_a in SENSIBLES))


def resolver_modelo(cargas, flota=None):
    """Devuelve las asignaciones como {id_vehículo: [índices de cargas]}."""
    flota = VEHICULOS if flota is None else flota
    n, m = len(cargas), len(flota)
    nv = n * m + m  # x[k,j] y y[j]
    filas, inferiores, superiores = [], [], []

    # Cada carga a exactamente un vehículo
    for k in range(n):
        fila = np.zeros(nv)
        fila[k*m:(k+1)*m] = 1
        filas.append(fila); inferiores.append(1); superiores.append(1)

    # Capacidad
    for j, vehiculo in enumerate(flota):
        fila = np.zeros(nv)
        for k, carga in enumerate(cargas):
            fila[k*m+j] = carga[2]
        fila[n*m+j] = -vehiculo["capacidad"]
        filas.append(fila); inferiores.append(-np.inf); superiores.append(0)

    # x[k,j] <= y[j]
    for k in range(n):
        for j in range(m):
            fila = np.zeros(nv)
            fila[k*m+j] = 1
            fila[n*m+j] = -1
            filas.append(fila); inferiores.append(-np.inf); superiores.append(0)

    # Incompatibilidad
    for k in range(n):
        for l in range(k+1, n):
            if incompatibles(cargas[k][1], cargas[l][1]):
                for j in range(m):
                    fila = np.zeros(nv)
                    fila[k*m+j] = 1
                    fila[l*m+j] = 1
                    filas.append(fila); inferiores.append(-np.inf); superiores.append(1)

    A = np.vstack(filas)
    restricciones = LinearConstraint(A, inferiores, superiores)
    limites = Bounds(np.zeros(nv), np.ones(nv))
    integridad = np.ones(nv)

    # Etapa 1: minimizar vehículos
    objetivo_vehiculos = np.zeros(nv)
    objetivo_vehiculos[n*m:] = 1
    r1 = milp(objetivo_vehiculos, integrality=integridad,
              bounds=limites, constraints=restricciones)
    if not r1.success:
        return {"factible": False, "estado": r1.message}

    minimo = int(round(r1.fun))

    # Etapa 2: minimizar costo con el mínimo de vehículos fijo
    fila_conteo = np.zeros(nv)
    fila_conteo[n*m:] = 1
    A2 = np.vstack([A, fila_conteo])
    inf2 = list(inferiores) + [minimo]
    sup2 = list(superiores) + [minimo]
    objetivo_costo = np.zeros(nv)
    objetivo_costo[n*m:] = [v["costo"] for v in flota]

    r2 = milp(objetivo_costo, integrality=integridad, bounds=limites,
              constraints=LinearConstraint(A2, inf2, sup2))
    if not r2.success:
        return {"factible": False, "estado": r2.message}

    x = np.rint(r2.x[:n*m]).reshape(n, m)
    y = np.rint(r2.x[n*m:])
    asignaciones = {}
    for j in range(m):
        if y[j] > 0.5:
            asignaciones[flota[j]["id"]] = [k for k in range(n) if x[k, j] > 0.5]
    return {
        "factible": True,
        "vehiculos": minimo,
        "costo": int(round(r2.fun)),
        "asignaciones": asignaciones,
    }


def first_fit_decreasing(cargas, flota=None):
    """Heurística de comparación. Devuelve None si no logra ubicar todas las cargas."""
    flota = VEHICULOS if flota is None else flota
    orden_cargas = sorted(range(len(cargas)), key=lambda k: cargas[k][2], reverse=True)
    orden_vehiculos = sorted(range(len(flota)),
                             key=lambda j: flota[j]["capacidad"], reverse=True)
    restante = [v["capacidad"] for v in flota]
    asignadas = [[] for _ in flota]

    for k in orden_cargas:
        _, producto, kg = cargas[k]
        ubicado = False
        for j in orden_vehiculos:
            if restante[j] < kg:
                continue
            if any(incompatibles(producto, cargas[o][1]) for o in asignadas[j]):
                continue
            asignadas[j].append(k)
            restante[j] -= kg
            ubicado = True
            break
        if not ubicado:
            return None

    return {flota[j]["id"]: asignadas[j] for j in range(len(flota)) if asignadas[j]}


def costo_de(asignaciones, flota):
    costo = {v["id"]: v["costo"] for v in flota}
    return sum(costo[vid] for vid in asignaciones)


def capacidad_de(asignaciones, flota):
    cap = {v["id"]: v["capacidad"] for v in flota}
    return sum(cap[vid] for vid in asignaciones)


def verificar(cargas, flota, asignaciones):
    """Comprueba completitud, capacidad y compatibilidad. Devuelve los errores."""
    cap = {v["id"]: v["capacidad"] for v in flota}
    errores = []
    vistos = sorted(k for ks in asignaciones.values() for k in ks)
    if vistos != list(range(len(cargas))):
        errores.append("completitud: alguna carga sin asignar o repetida")
    for vid, ks in asignaciones.items():
        carga_total = sum(cargas[k][2] for k in ks)
        if carga_total > cap[vid]:
            errores.append(f"capacidad: {vid} lleva {carga_total} kg > {cap[vid]} kg")
        for a, b in combinations(ks, 2):
            if incompatibles(cargas[a][1], cargas[b][1]):
                errores.append(f"compatibilidad: {vid} mezcla {cargas[a][1]} con {cargas[b][1]}")
    return errores


def resumen(nombre, cargas, flota=None):
    flota = VEHICULOS if flota is None else flota
    total = sum(c[2] for c in cargas)
    emisores = sum(c[2] for c in cargas if c[1] in EMISORES)
    sensibles = sum(c[2] for c in cargas if c[1] in SENSIBLES)
    optimo = resolver_modelo(cargas, flota)
    heuristica = first_fit_decreasing(cargas, flota)
    print(f"\nEscenario {nombre}: {len(set(c[0] for c in cargas))} agricultores, "
          f"{len(cargas)} cargas, {total} kg (emisores: {emisores}, lechuga: {sensibles})")
    if not optimo["factible"]:
        print("Modelo: INVIABLE -", optimo["estado"])
        return None

    asign = optimo["asignaciones"]
    util = total / capacidad_de(asign, flota)
    errores = verificar(cargas, flota, asign)
    print(f"Modelo exacto: {optimo['vehiculos']} vehículos; {optimo['costo']} UC; "
          f"utilización {100*util:.1f}%")
    print("Verificación:", "OK" if not errores else "; ".join(errores))
    print("Asignación exacta:")
    for vid, ks in asign.items():
        lotes = [cargas[k] for k in ks]
        print(f"  {vid}: {lotes} -> {sum(c[2] for c in lotes)} kg")

    if heuristica is None:
        print("FFD: no logra asignar todas las cargas")
        veh_ffd = costo_ffd = None
    else:
        veh_ffd, costo_ffd = len(heuristica), costo_de(heuristica, flota)
        err_ffd = verificar(cargas, flota, heuristica)
        print(f"FFD: {veh_ffd} vehículos; {costo_ffd} UC"
              + ("" if not err_ffd else " | ERRORES: " + "; ".join(err_ffd)))
    return {"nombre": nombre, "total": total, "veh": optimo["vehiculos"],
            "costo": optimo["costo"], "util": util,
            "veh_ffd": veh_ffd, "costo_ffd": costo_ffd, "errores": errores}


if __name__ == "__main__":
    filas = [resumen(nombre, cargas) for nombre, cargas in ESCENARIOS.items()]

    print("\n=== Resumen ===")
    print(f"{'Escenario':<10}{'Carga':>7}{'Veh.':>6}{'Costo':>7}{'Veh.FFD':>9}{'Costo FFD':>11}{'Util.':>8}")
    ahorros = []
    for f in filas:
        print(f"{f['nombre']:<10}{f['total']:>7}{f['veh']:>6}{f['costo']:>7}"
              f"{f['veh_ffd']:>9}{f['costo_ffd']:>11}{100*f['util']:>7.1f}%")
        ahorros.append(1 - f["costo"] / f["costo_ffd"])
    print("Ahorro frente a FFD: " + ", ".join(f"{100*a:.1f}%" for a in ahorros)
          + f" (promedio {100*np.mean(ahorros):.1f}%)")

    # Prueba de estrés: carga total = capacidad total, pero la incompatibilidad
    # exige separar 1.100 kg de emisores y 900 kg de lechuga.
    cargas_prueba = [
        ("F1", "manzana", 600), ("F2", "tomate", 500),
        ("F3", "lechuga", 500), ("F4", "lechuga", 400),
    ]
    flota_2 = [{"id": "A", "capacidad": 1000, "costo": 1},
               {"id": "B", "capacidad": 1000, "costo": 1}]
    flota_3 = flota_2 + [{"id": "C", "capacidad": 1000, "costo": 1}]

    r2 = resolver_modelo(cargas_prueba, flota_2)
    print("\nPrueba de estrés con 2 vehículos de 1.000 kg:")
    print("  Factible:", r2["factible"], "(esperado: False)")
    r3 = resolver_modelo(cargas_prueba, flota_3)
    print("Con un tercer vehículo:")
    print("  Factible:", r3["factible"], "| vehículos:", r3.get("vehiculos"),
          "(esperado: True, 3)")