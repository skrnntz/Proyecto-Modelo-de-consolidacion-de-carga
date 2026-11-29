# -*- coding: utf-8 -*-
"""
Simulación de consolidación de cargas agroalimentarias - Región del Maule.
Requiere: Python 3.10+, numpy y scipy.
Instalación: pip install numpy scipy
Los pesos, capacidades y costos son SUPUESTOS SINTÉTICOS, no datos observados.
"""

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

VEHICULOS = [
    {"id": "V1", "capacidad": 500, "costo": 10},
    {"id": "V2", "capacidad": 700, "costo": 12},
    {"id": "V3", "capacidad": 800, "costo": 14},
    {"id": "V4", "capacidad": 1000, "costo": 17},
    {"id": "V5", "capacidad": 1200, "costo": 20},
]

# Una fila equivale a un lote/carga independiente.
# Formato: (agricultor, producto, kg)
ESCENARIOS = {
    "Pequeno": [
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
    """Simplificación: emisor de etileno + lechuga no pueden compartir vehículo."""
    return ((producto_a in EMISORES and producto_b in SENSIBLES) or
            (producto_b in EMISORES and producto_a in SENSIBLES))

def resolver_modelo(cargas):
    """Optimización lexicográfica: primero vehículos, luego costo."""
    n, m = len(cargas), len(VEHICULOS)
    nv = n * m + m  # x[k,j] y y[j]
    filas, inferiores, superiores = [], [], []

    # Cada carga se asigna exactamente a un vehículo.
    for k in range(n):
        fila = np.zeros(nv)
        fila[k*m:(k+1)*m] = 1
        filas.append(fila); inferiores.append(1); superiores.append(1)

    # Capacidad: sum(q[k] x[k,j]) <= Q[j] y[j].
    for j, vehiculo in enumerate(VEHICULOS):
        fila = np.zeros(nv)
        for k, carga in enumerate(cargas):
            fila[k*m+j] = carga[2]
        fila[n*m+j] = -vehiculo["capacidad"]
        filas.append(fila); inferiores.append(-np.inf); superiores.append(0)

    # Una carga solo puede asignarse a un vehículo utilizado.
    for k in range(n):
        for j in range(m):
            fila = np.zeros(nv)
            fila[k*m+j] = 1
            fila[n*m+j] = -1
            filas.append(fila); inferiores.append(-np.inf); superiores.append(0)

    # Incompatibilidad entre pares de cargas.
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

    # Etapa 1: minimizar cantidad de vehículos.
    objetivo_vehiculos = np.zeros(nv)
    objetivo_vehiculos[n*m:] = 1
    r1 = milp(objetivo_vehiculos, integrality=integridad,
              bounds=limites, constraints=restricciones)
    if not r1.success:
        return {"factible": False, "estado": r1.message}

    minimo = int(round(r1.fun))

    # Etapa 2: fijar el mínimo número de vehículos y minimizar su costo.
    fila_conteo = np.zeros(nv)
    fila_conteo[n*m:] = 1
    A2 = np.vstack([A, fila_conteo])
    inf2 = list(inferiores) + [minimo]
    sup2 = list(superiores) + [minimo]
    objetivo_costo = np.zeros(nv)
    objetivo_costo[n*m:] = [v["costo"] for v in VEHICULOS]

    r2 = milp(objetivo_costo, integrality=integridad, bounds=limites,
              constraints=LinearConstraint(A2, inf2, sup2))
    if not r2.success:
        return {"factible": False, "estado": r2.message}

    x = np.rint(r2.x[:n*m]).reshape(n, m)
    y = np.rint(r2.x[n*m:])
    asignaciones = {}
    for j in range(m):
        if y[j] > 0.5:
            asignaciones[VEHICULOS[j]["id"]] = [
                cargas[k] for k in range(n) if x[k, j] > 0.5
            ]
    return {
        "factible": True,
        "vehiculos": minimo,
        "costo": int(round(r2.fun)),
        "asignaciones": asignaciones,
    }

def first_fit_decreasing(cargas):
    """FFD adaptado: cargas por peso descendente; vehículos por capacidad descendente."""
    orden_cargas = sorted(cargas, key=lambda c: c[2], reverse=True)
    orden_vehiculos = sorted(
        range(len(VEHICULOS)),
        key=lambda j: VEHICULOS[j]["capacidad"],
        reverse=True
    )
    restante = [v["capacidad"] for v in VEHICULOS]
    asignadas = [[] for _ in VEHICULOS]

    for carga in orden_cargas:
        _, producto, kg = carga
        ubicado = False
        for j in orden_vehiculos:
            if restante[j] < kg:
                continue
            if any(incompatibles(producto, existente[1])
                   for existente in asignadas[j]):
                continue
            asignadas[j].append(carga)
            restante[j] -= kg
            ubicado = True
            break
        if not ubicado:
            return None

    return {
        VEHICULOS[j]["id"]: asignadas[j]
        for j in range(len(VEHICULOS)) if asignadas[j]
    }

def resumen(nombre, cargas):
    total = sum(c[2] for c in cargas)
    optimo = resolver_modelo(cargas)
    heuristica = first_fit_decreasing(cargas)
    print(f"\nEscenario {nombre}: {len(set(c[0] for c in cargas))} agricultores, "
          f"{len(cargas)} cargas, {total} kg")
    if not optimo["factible"]:
        print("Modelo: INFACTIBLE", optimo["estado"])
        return
    capacidad_usada = sum(
        next(v["capacidad"] for v in VEHICULOS if v["id"] == vid)
        for vid in optimo["asignaciones"]
    )
    print(f"Modelo exacto: {optimo['vehiculos']} vehículos; "
          f"{optimo['costo']} UC; utilización {100*total/capacidad_usada:.1f}%")
    print("Asignación exacta:")
    for vid, lotes in optimo["asignaciones"].items():
        print(f"  {vid}: {lotes} -> {sum(c[2] for c in lotes)} kg")
    costo_ffd = sum(
        next(v["costo"] for v in VEHICULOS if v["id"] == vid)
        for vid in heuristica
    )
    print(f"FFD: {len(heuristica)} vehículos; {costo_ffd} UC")

if __name__ == "__main__":
    for nombre, cargas in ESCENARIOS.items():
        resumen(nombre, cargas)

    # Prueba de estrés: la capacidad total suma 2.000 kg,
    # pero la compatibilidad obliga a separar 1.100 kg de emisores
    # y 900 kg de lechuga. Dos vehículos de 1.000 kg no bastan.
    flota_prueba = [
        {"id": "A", "capacidad": 1000, "costo": 1},
        {"id": "B", "capacidad": 1000, "costo": 1},
    ]
    cargas_prueba = [
        ("F1", "manzana", 600), ("F2", "tomate", 500),
        ("F3", "lechuga", 500), ("F4", "lechuga", 400),
    ]
    # Se reutiliza el mismo modelo cambiando temporalmente la flota.
    flota_original = VEHICULOS[:]
    VEHICULOS[:] = flota_prueba
    resultado = resolver_modelo(cargas_prueba)
    print("\nPrueba de incompatibilidad con 2 vehículos de 1.000 kg:")
    print("Factible:", resultado["factible"])
    print("Resultado esperado: infactible por incompatibilidad, "
          "aunque carga total = capacidad total = 2.000 kg.")
    VEHICULOS[:] = flota_original
