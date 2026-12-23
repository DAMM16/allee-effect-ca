"""Análisis racional de campo medio aportado por el usuario.

Conserva el aislamiento de Sturm, las preimágenes y la prueba de invariancia.
Un extremo de J no certifica un umbral de persistencia si J no es invariante.
"""
import sympy as sp
import csv

from math import comb
from itertools import combinations_with_replacement
from functools import lru_cache


x = sp.Symbol("x")
X = sp.Poly(x, x, domain=sp.QQ)


# ============================================================
# 1. Construcción del polinomio de campo medio
# ============================================================

@lru_cache(maxsize=None)
def probabilidad_binomial(N, a, b):

    expresion = sum(
        comb(N, k) * x**k * (1 - x)**(N - k)
        for k in range(a, b + 1)
    )

    return sp.Poly(expresion, x, domain=sp.QQ)


def campo_medio(a, b, c, d, r=1):

    N = (2*r + 1)**2 - 1

    if not (1 <= a <= b <= N and 0 <= c <= d <= N):
        raise ValueError("Intervalos de nacimiento o supervivencia inválidos.")

    nacimiento = probabilidad_binomial(N, a, b)
    supervivencia = probabilidad_binomial(N, c, d)

    F = (1 - X) * nacimiento + X * supervivencia

    return F


# ============================================================
# 2. Eliminación de la raíz del origen
# ============================================================

def eliminar_raiz_cero(P):

    if P.is_zero:
        return P

    while P.eval(0) == 0:
        P = P.exquo(X)

    return P


# ============================================================
# 3. Teorema de Sturm
# ============================================================

def variaciones_signo(sucesion, t):

    signos = []

    for polinomio in sucesion:

        valor = polinomio.eval(t)

        if valor > 0:
            signos.append(1)

        elif valor < 0:
            signos.append(-1)

    return sum(
        signos[i] != signos[i + 1]
        for i in range(len(signos) - 1)
    )


def numero_raices(sucesion, a, b):

    return (
        variaciones_signo(sucesion, a)
        - variaciones_signo(sucesion, b)
    )


def sturm_normalizado(P):
    """Sucesión de Sturm con factores positivos eliminados en cada paso.

    Quitar denominadores y contenido positivo conserva todos los signos
    y evita el crecimiento innecesario de fracciones en grados altos.
    No se cambia el conteo de raíces ni la bisección del código aportado.
    """
    def normalizar(Q):
        return Q.clear_denoms()[1].primitive()[1]

    P = normalizar(P)
    sucesion = [P, normalizar(P.diff())]
    while not sucesion[-1].is_zero:
        resto = normalizar(-sucesion[-2].rem(sucesion[-1]))
        if resto.is_zero:
            break
        sucesion.append(resto)
    return [Q for Q in sucesion if not Q.is_zero]


# ============================================================
# 4. Aislamiento de raíces mediante Sturm y bisección
# ============================================================

def aislar_raices(P, tolerancia):

    if P.is_zero or P.degree() == 0:
        return []

    # Eliminar multiplicidades para el aislamiento.
    Q = P.sqf_part()

    # Excluir las raíces de los extremos 0 y 1.
    if Q.eval(0) == 0:
        Q = Q.exquo(X)

    if Q.eval(1) == 0:
        Q = Q.exquo(X - 1)

    if Q.degree() == 0:
        return []

    sucesion = sturm_normalizado(Q)
    raices = []

    def dividir(a, b):

        cantidad = numero_raices(sucesion, a, b)

        if cantidad == 0:
            return

        # Si existe exactamente una raíz, aplicar bisección.
        if cantidad == 1:

            fa = Q.eval(a)

            while b - a > tolerancia or a == 0 or b == 1:

                m = (a + b) / 2
                fm = Q.eval(m)

                if fm == 0:
                    a = (a + m) / 2
                    b = (m + b) / 2
                    fa = Q.eval(a)

                elif fa * fm < 0:
                    b = m

                else:
                    a = m
                    fa = fm

            raices.append((a, b))
            return

        # Si existen varias raíces, dividir el intervalo.
        m = (a + b) / 2

        # Evitar una raíz en el extremo de un subintervalo.
        while Q.eval(m) == 0:
            m = (a + m) / 2

        dividir(a, m)
        dividir(m, b)

    dividir(sp.S.Zero, sp.S.One)

    return sorted(raices)


def punto_medio(intervalo):

    a, b = intervalo

    return (a + b) / 2


# ============================================================
# 5. Determinación del umbral inferior
# ============================================================

def umbral_inferior(F, tolerancia):

    P = F - X
    Q = eliminar_raiz_cero(P)

    if Q.is_zero:
        return None, "Identidad"

    # Estudio del crecimiento cerca del origen.
    if Q.eval(0) > 0:
        return None, "Crecimiento a bajas densidades"

    raices = aislar_raices(Q, tolerancia)

    if not raices:
        return None, "Decrecimiento en todo (0,1)"

    # Primera raíz positiva.
    u, v = raices[0]

    # Comprobar el cambio de signo en el polinomio original.
    if Q.eval(u) < 0 and Q.eval(v) > 0:
        return (u, v), "Efecto Allee fuerte"

    return None, "Contacto tangencial"


# ============================================================
# 6. Determinación de los puntos críticos
# ============================================================

def puntos_criticos(F, tolerancia):

    return aislar_raices(F.diff(), tolerancia)


def valores_criticos(F, criticos, N):

    valores = []

    for u, v in criticos:

        m = (u + v) / 2
        valor = F.eval(m)

        # Para estos mapas de campo medio se cumple
        # |F'(x)| <= N + 1.
        error = (N + 1) * (v - u) / 2

        valores.append((valor - error, valor + error))

    return valores


# ============================================================
# 7. Preimágenes del umbral inferior
# ============================================================

def preimagenes_umbral(F, A, valores, tolerancia):

    a_inf, a_sup = A

    # Comprobar que ningún valor crítico coincide con
    # el intervalo que encierra al umbral inferior.
    for minimo, maximo in valores:

        if minimo <= a_sup and maximo >= a_inf:
            raise ArithmeticError(
                "Se requiere mayor precisión o existe una tangencia."
            )

    # Encerrar las raíces de F(x) = A utilizando las
    # dos cotas racionales del umbral inferior.
    H_inf = F - a_inf
    H_sup = F - a_sup

    raices_inf = aislar_raices(H_inf, tolerancia)
    raices_sup = aislar_raices(H_sup, tolerancia)

    if len(raices_inf) != len(raices_sup):
        raise ArithmeticError("Se requiere mayor precisión.")

    preimagenes = []

    for intervalo_1, intervalo_2 in zip(raices_inf, raices_sup):

        izquierda = min(intervalo_1[0], intervalo_2[0])
        derecha = max(intervalo_1[1], intervalo_2[1])

        preimagenes.append((izquierda, derecha))

    if not preimagenes:
        raise ArithmeticError("No se pudo aislar la raíz A.")

    # La primera preimagen es el propio punto fijo A.
    preimagenes[0] = A

    return preimagenes


# ============================================================
# 8. Construcción del conjunto J = {x : F(x) >= A}
# ============================================================

def construir_intervalos(F, preimagenes):

    extremos = preimagenes.copy()

    if F.eval(1) == 1:
        extremos.append((sp.S.One, sp.S.One))

    if len(extremos) % 2 != 0:
        raise ArithmeticError("Número de extremos inconsistente.")

    return [
        (extremos[i], extremos[i + 1])
        for i in range(0, len(extremos), 2)
    ]


# ============================================================
# 9. Verificación de la invariancia
# ============================================================

def verificar_invariancia(F, intervalos, valores):

    # El extremo derecho de la primera componente de J.
    D_inf, D_sup = intervalos[0][1]

    if D_inf == 1:
        return True

    # Calcular cotas para el máximo global de F.
    maximo_inf = max(
        [F.eval(0), F.eval(1)]
        + [u for u, v in valores]
    )

    maximo_sup = max(
        [F.eval(0), F.eval(1)]
        + [v for u, v in valores]
    )

    # F(J) está contenido en la primera componente de J.
    if maximo_sup <= D_inf:
        return True

    if maximo_inf > D_sup:
        return False

    raise ArithmeticError(
        "Precisión insuficiente para verificar la invariancia."
    )


# ============================================================
# 10. Análisis completo de una regla
# ============================================================

def analizar_regla(a, b, c, d, r=1, decimales=12):

    N = (2*r + 1)**2 - 1
    F = campo_medio(a, b, c, d, r)

    resultado = {
        "regla": f"B[{a},{b}]/S[{c},{d}]",
        "radio": r,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "clasificacion": None,
        "umbral_inferior": None,
        "umbral_superior": None,
        "derivada_umbral_inferior": None,
        "intervalos_J": [],
        "J_invariante": None,
        "ventana_unica": None
    }

    # Aumentar la precisión si los intervalos de aislamiento
    # no permiten decidir alguna comparación.
    for cifras in (decimales + 6, decimales + 15, decimales + 30):

        tolerancia = sp.Rational(1, 10**cifras)

        try:

            A, clasificacion = umbral_inferior(F, tolerancia)

            resultado["clasificacion"] = clasificacion

            if A is None:
                return resultado

            criticos = puntos_criticos(F, tolerancia)

            valores = valores_criticos(F, criticos, N)

            preimagenes = preimagenes_umbral(
                F, A, valores, tolerancia
            )

            intervalos = construir_intervalos(F, preimagenes)

            B = intervalos[-1][1]

            invariante = verificar_invariancia(
                F, intervalos, valores
            )

            def aproximar(intervalo):
                return sp.N(punto_medio(intervalo), decimales)

            resultado["umbral_inferior"] = aproximar(A)
            resultado["umbral_superior"] = aproximar(B)

            resultado["derivada_umbral_inferior"] = sp.N(
                F.diff().eval(punto_medio(A)),
                decimales
            )

            resultado["intervalos_J"] = [
                (aproximar(u), aproximar(v))
                for u, v in intervalos
            ]

            resultado["J_invariante"] = invariante

            resultado["ventana_unica"] = (
                invariante and len(intervalos) == 1
            )

            if not invariante:
                resultado["clasificacion"] = (
                    "Efecto Allee fuerte. "
                    "Requiere estudiar preimágenes sucesivas"
                )

            elif len(intervalos) > 1:
                resultado["clasificacion"] = (
                    "Efecto Allee fuerte con múltiples ventanas"
                )

            return resultado

        except ArithmeticError:
            continue

    resultado["clasificacion"] = (
        "Caso degenerado o precisión insuficiente"
    )

    return resultado


# ============================================================
# 11. Análisis sistemático de todas las reglas
# ============================================================

def analizar_todas_las_reglas(
    r=1,
    archivo="umbrales_allee.csv",
    decimales=12
):

    N = (2*r + 1)**2 - 1

    nacimientos = combinations_with_replacement(
        range(1, N + 1), 2
    )

    escritor = None

    with open(archivo, "w", newline="", encoding="utf-8") as f:

        for a, b in nacimientos:

            supervivencias = combinations_with_replacement(
                range(N + 1), 2
            )

            for c, d in supervivencias:

                resultado = analizar_regla(
                    a, b, c, d, r, decimales
                )

                if escritor is None:

                    escritor = csv.DictWriter(
                        f,
                        fieldnames=resultado.keys()
                    )

                    escritor.writeheader()

                escritor.writerow(resultado)


# ============================================================
# 12. Ejemplos de uso
# ============================================================

# Juego de la Vida.
#
# resultado = analizar_regla(3, 3, 2, 3)
#
# for clave, valor in resultado.items():
#     print(clave, "=", valor)


# Regla con múltiples ventanas de persistencia.
#
# resultado = analizar_regla(3, 5, 7, 7)
# print(resultado)


# Análisis de todas las reglas de radio 1.
#
# analizar_todas_las_reglas(
#     r=1,
#     archivo="umbrales_allee_r1.csv",
#     decimales=12
# )
