from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class BSRule:
    """Regla outer-totalistic determinista B/S."""

    birth: frozenset[int]
    survival: frozenset[int]

    @classmethod
    def from_iterables(
        cls,
        birth: Iterable[int],
        survival: Iterable[int],
    ) -> "BSRule":
        return cls(
            frozenset(birth),
            frozenset(survival),
        )

    @property
    def name(self) -> str:
        b = "".join(map(str, sorted(self.birth)))
        s = "".join(map(str, sorted(self.survival)))
        return f"B{b}/S{s}"
def _consecutive_blocks(values: frozenset[int]) -> list[list[int]]:
    """
    Divide un conjunto de enteros en bloques consecutivos.

    Ejemplos
    --------
    {2, 3, 4}       -> [[2, 3, 4]]
    {1, 2, 5, 6}    -> [[1, 2], [5, 6]]
    {3}             -> [[3]]
    """

    if not values:
        return []

    values = sorted(values)

    blocks = [[values[0]]]

    for x in values[1:]:

        if x == blocks[-1][-1] + 1:
            blocks[-1].append(x)

        else:
            blocks.append([x])

    return blocks


def count_set_to_intervals(
    values: frozenset[int],
    z_reference: int,
) -> list[tuple[float, float]]:
    """
    Convierte un conjunto de valores discretos k en intervalos
    de densidad local.

    Cada bloque consecutivo:

        {a, a+1, ..., b}

    se interpreta como el intervalo:

        [(a - 1/2)/z_ref, (b + 1/2)/z_ref]

    recortado a [0,1].

    Ejemplo:
        z_ref = 8
        B = {3}

        -> [2.5/8, 3.5/8]
        -> [0.3125, 0.4375]

    Ejemplo:
        z_ref = 8
        S = {2,3}

        -> [1.5/8, 3.5/8]
        -> [0.1875, 0.4375]
    """

    blocks = _consecutive_blocks(values)

    intervals = []

    for block in blocks:

        a = block[0]
        b = block[-1]

        q_min = (a - 0.5) / z_reference
        q_max = (b + 0.5) / z_reference

        q_min = max(0.0, q_min)
        q_max = min(1.0, q_max)

        intervals.append(
            (q_min, q_max)
        )

    return intervals


def intervals_to_count_set(
    intervals: list[tuple[float, float]],
    z_target: int,
) -> frozenset[int]:
    """
    Convierte intervalos de densidad local en un conjunto
    discreto de números de vecinos para z_target.

    Se incluye k si:

        k / z_target

    pertenece a alguno de los intervalos.
    """

    result = set()

    eps = 1e-12

    for k in range(z_target + 1):

        q = k / z_target

        for q_min, q_max in intervals:

            if (
                q_min - eps
                <= q
                <= q_max + eps
            ):

                result.add(k)
                break

    return frozenset(result)


def scale_count_set_interval(
    values: frozenset[int],
    z_reference: int,
    z_target: int,
) -> frozenset[int]:
    """
    Escala un conjunto B o S preservando intervalos
    de densidad local.

    Ejemplo:
        z_ref = 8
        B = {3}

        intervalo:
            [0.3125, 0.4375]

        para z=24:
            B -> {8,9,10}

        para z=48:
            B -> {15,16,17,18,19,20,21}
    """

    intervals = count_set_to_intervals(
        values,
        z_reference,
    )

    return intervals_to_count_set(
        intervals,
        z_target,
    )


def scale_rule(
    rule: BSRule,
    z_reference: int,
    z_target: int,
) -> BSRule:
    """
    Escala una regla B/S preservando intervalos
    de densidad local.

    Esta versión reemplaza la normalización puntual anterior.
    """

    birth = scale_count_set_interval(
        rule.birth,
        z_reference,
        z_target,
    )

    survival = scale_count_set_interval(
        rule.survival,
        z_reference,
        z_target,
    )

    return BSRule(
        birth=birth,
        survival=survival,
    )

# ============================================================
# Vecindarios
# ============================================================

def neighborhood_offsets(
    radius: int,
    kind: str = "moore",
):
    """
    Devuelve los desplazamientos (di, dj) del vecindario.

    Parameters
    ----------
    radius : int
        Radio del vecindario.
    kind : str
        "moore" o "von_neumann".
    """

    if radius < 1:
        raise ValueError("radius debe ser >= 1")

    offsets = []

    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):

            if di == 0 and dj == 0:
                continue

            if kind == "moore":
                offsets.append((di, dj))

            elif kind == "von_neumann":
                if abs(di) + abs(dj) <= radius:
                    offsets.append((di, dj))

            else:
                raise ValueError(
                    "kind debe ser 'moore' o 'von_neumann'"
                )

    return offsets


def neighborhood_size(
    radius: int,
    kind: str = "moore",
) -> int:
    """Cantidad de vecinos del vecindario."""

    return len(
        neighborhood_offsets(
            radius,
            kind,
        )
    )


# ============================================================
# Condiciones iniciales
# ============================================================

def initialize_bernoulli(
    L: int,
    rho0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Inicialización Bernoulli independiente.

    Cada celda está ocupada con probabilidad rho0.
    """

    return (
        rng.random((L, L)) < rho0
    ).astype(np.uint8)


def initialize_cluster(
    L: int,
    rho0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Inicialización agrupada.

    Se ocupan aproximadamente rho0*L^2 celdas formando
    un cluster compacto alrededor de un centro aleatorio.
    """

    n = int(round(rho0 * L * L))

    grid = np.zeros(
        (L, L),
        dtype=np.uint8,
    )

    if n <= 0:
        return grid

    if n >= L * L:
        return np.ones(
            (L, L),
            dtype=np.uint8,
        )

    ci, cj = rng.integers(
        0,
        L,
        size=2,
    )

    coords = []

    for i in range(L):
        for j in range(L):

            di = min(
                (i - ci) % L,
                (ci - i) % L,
            )

            dj = min(
                (j - cj) % L,
                (cj - j) % L,
            )

            d2 = di * di + dj * dj

            coords.append(
                (d2, i, j)
            )

    coords.sort(
        key=lambda x: x[0]
    )

    for _, i, j in coords[:n]:
        grid[i, j] = 1

    return grid


# ============================================================
# Dinámica del autómata celular
# ============================================================

def count_neighbors(
    grid: np.ndarray,
    radius: int = 1,
    kind: str = "moore",
    boundary: str = "zero",
) -> np.ndarray:
    """
    Cuenta vecinos ocupados con borde de ceros o periódico.
    """

    if boundary not in {"zero", "periodic"}:
        raise ValueError("boundary debe ser 'zero' o 'periodic'")

    if boundary == "zero":
        padded = np.pad(
            grid,
            radius,
            mode="constant",
            constant_values=0,
        )

    count = np.zeros_like(
        grid,
        dtype=np.int16,
    )

    for di, dj in neighborhood_offsets(
        radius,
        kind,
    ):
        if boundary == "periodic":
            count += np.roll(
                np.roll(
                    grid,
                    di,
                    axis=0,
                ),
                dj,
                axis=1,
            )
        else:
            count += padded[
                radius + di : radius + di + grid.shape[0],
                radius + dj : radius + dj + grid.shape[1],
            ]

    return count


def step(
    grid: np.ndarray,
    rule: BSRule,
    radius: int = 1,
    kind: str = "moore",
    boundary: str = "zero",
) -> np.ndarray:
    """
    Actualización sincrónica determinista outer-totalistic.

    Reglas:

        0 -> 1 si n_vecinos pertenece a B
        1 -> 1 si n_vecinos pertenece a S
        en otro caso -> 0
    """

    n = count_neighbors(
        grid,
        radius,
        kind,
        boundary,
    )

    birth = np.isin(
        n,
        list(rule.birth),
    )

    survive = np.isin(
        n,
        list(rule.survival),
    )

    return np.where(
        grid == 1,
        survive,
        birth,
    ).astype(np.uint8)


def simulate(
    L: int,
    rule: BSRule,
    rho0: float,
    steps: int,
    radius: int = 1,
    kind: str = "moore",
    seed: int | None = None,
    init: str = "bernoulli",
    return_final_grid: bool = False,
    boundary: str = "zero",
):
    """
    Simula el autómata y devuelve la densidad poblacional
    rho(t) para t=0,...,steps.
    """

    rng = np.random.default_rng(seed)

    if init == "bernoulli":

        grid = initialize_bernoulli(
            L,
            rho0,
            rng,
        )

    elif init == "cluster":

        grid = initialize_cluster(
            L,
            rho0,
            rng,
        )

    else:

        raise ValueError(
            "init debe ser 'bernoulli' o 'cluster'"
        )

    densities = np.empty(
        steps + 1,
        dtype=float,
    )

    densities[0] = grid.mean()

    for t in range(
        1,
        steps + 1,
    ):

        grid = step(
            grid,
            rule,
            radius,
            kind,
            boundary,
        )

        densities[t] = grid.mean()

    if return_final_grid:
        return densities, grid

    return densities


# ============================================================
# Campo medio
# ============================================================

def mean_field_map(
    rho: float | np.ndarray,
    rule: BSRule,
    z: int,
) -> float | np.ndarray:
    """
    Aproximación de campo medio de una regla B/S.

    F(rho) =

    (1-rho)
        sum_{k in B}
        C(z,k) rho^k (1-rho)^(z-k)

    +

    rho
        sum_{k in S}
        C(z,k) rho^k (1-rho)^(z-k)
    """

    rho = np.asarray(
        rho,
        dtype=float,
    )

    birth_term = np.zeros_like(
        rho,
        dtype=float,
    )

    survival_term = np.zeros_like(
        rho,
        dtype=float,
    )

    for k in rule.birth:

        if 0 <= k <= z:

            birth_term += (
                comb(z, k)
                * rho**k
                * (1 - rho)**(z - k)
            )

    for k in rule.survival:

        if 0 <= k <= z:

            survival_term += (
                comb(z, k)
                * rho**k
                * (1 - rho)**(z - k)
            )

    out = (
        (1 - rho) * birth_term
        + rho * survival_term
    )

    if out.ndim == 0:
        return float(out)

    return out


def mean_field_trajectory(
    rho0: float,
    rule: BSRule,
    z: int,
    steps: int,
) -> np.ndarray:
    """
    Itera el mapa de campo medio:

        rho_{t+1} = F(rho_t)
    """

    x = np.empty(
        steps + 1,
        dtype=float,
    )

    x[0] = rho0

    for t in range(steps):

        x[t + 1] = mean_field_map(
            x[t],
            rule,
            z,
        )

    return x


# ============================================================
# Representación polinomial del campo medio
# ============================================================

def mean_field_polynomial_coefficients(
    rule: BSRule,
    z: int,
) -> np.ndarray:
    """
    Construye los coeficientes del polinomio F(rho).

    Devuelve los coeficientes en orden descendente,
    compatible con numpy.polyval y numpy.roots.

    Para nacimiento:

        (1-rho) C(z,k) rho^k (1-rho)^(z-k)

    Para supervivencia:

        rho C(z,k) rho^k (1-rho)^(z-k)
    """

    # máximo grado: z+1
    coeff = np.zeros(
        z + 2,
        dtype=float,
    )

    # --------------------------------------------------------
    # Nacimiento
    # --------------------------------------------------------

    for k in rule.birth:

        if not (0 <= k <= z):
            continue

        # C(z,k) rho^k (1-rho)^(z-k+1)

        for j in range(
            z - k + 2
        ):

            power = k + j

            coeff[power] += (
                comb(z, k)
                * comb(
                    z - k + 1,
                    j,
                )
                * ((-1) ** j)
            )

    # --------------------------------------------------------
    # Supervivencia
    # --------------------------------------------------------

    for k in rule.survival:

        if not (0 <= k <= z):
            continue

        # C(z,k) rho^(k+1) (1-rho)^(z-k)

        for j in range(
            z - k + 1
        ):

            power = k + 1 + j

            coeff[power] += (
                comb(z, k)
                * comb(
                    z - k,
                    j,
                )
                * ((-1) ** j)
            )

    # coeff está en orden ascendente:
    #
    # coeff[0]
    # coeff[1] rho
    # coeff[2] rho^2
    # ...
    #
    # numpy usa orden descendente.

    return coeff[::-1]


# ============================================================
# Puntos fijos
# ============================================================

def fixed_points(
    rule: BSRule,
    z: int,
) -> list[dict]:
    """
    Calcula los puntos fijos de

        F(rho) = rho

    resolviendo directamente el polinomio

        F(rho) - rho = 0.

    Esto es mucho más rápido que evaluar miles de puntos
    para cada regla.
    """

    # coeficientes de F
    fcoeff = mean_field_polynomial_coefficients(
        rule,
        z,
    )

    # copia para construir F(rho)-rho
    coeff = fcoeff.copy()

    degree = len(coeff) - 1

    # posición correspondiente al término rho^1
    rho_index = degree - 1

    coeff[rho_index] -= 1.0

    # eliminar ceros líderes
    coeff = np.trim_zeros(
        coeff,
        trim="f",
    )

    if len(coeff) <= 1:
        return []

    roots = np.roots(coeff)

    real_roots = []

    for r in roots:

        if abs(r.imag) < 1e-8:

            x = float(r.real)

            if (
                -1e-8
                <= x
                <= 1.0 + 1e-8
            ):

                x = min(
                    1.0,
                    max(
                        0.0,
                        x,
                    ),
                )

                real_roots.append(x)

    real_roots.sort()

    # eliminar duplicados numéricos
    unique = []

    for x in real_roots:

        if (
            not unique
            or abs(
                x - unique[-1]
            )
            > 1e-6
        ):

            unique.append(x)

    # derivada de F
    derivative_coeff = np.polyder(
        fcoeff
    )

    result = []

    for x in unique:

        derivative = float(
            np.polyval(
                derivative_coeff,
                x,
            )
        )

        result.append(
            {
                "rho": x,
                "derivative": derivative,
                "stable": abs(derivative) < 1.0,
            }
        )

    return result


# ============================================================
# Detección de efecto Allee fuerte
# ============================================================

def strong_allee_signature(
    rule: BSRule,
    z: int,
):
    """
    Busca una firma de efecto Allee fuerte en campo medio.

    Condiciones:

        1. rho = 0 debe ser punto fijo estable.

        2. Debe existir un punto fijo interior A
           inestable.

        3. Debe existir un punto fijo interior K
           estable.

        4. Debe cumplirse:

               0 < A < K < 1

    Returns
    -------
    (bool, dict)

    Si encuentra una firma compatible:

        True, {
            "A_mf": ...,
            "K_mf": ...,
            "fixed_points": ...
        }
    """

    fps = fixed_points(
        rule,
        z,
    )

    zero = None

    interior = []

    for p in fps:

        if abs(
            p["rho"]
        ) < 1e-6:

            zero = p

        elif (
            1e-6
            < p["rho"]
            < 1.0 - 1e-6
        ):

            interior.append(p)

    # rho=0 debe existir y ser estable
    if (
        zero is None
        or not zero["stable"]
    ):

        return (
            False,
            {
                "fixed_points": fps
            },
        )

    unstable = [
        p
        for p in interior
        if not p["stable"]
    ]

    stable = [
        p
        for p in interior
        if p["stable"]
    ]

    # buscamos A inestable y K estable con A<K
    for A in unstable:

        for K in stable:

            if (
                A["rho"]
                < K["rho"]
            ):

                return (
                    True,
                    {
                        "A_mf": A["rho"],
                        "K_mf": K["rho"],
                        "fixed_points": fps,
                    },
                )

    return (
        False,
        {
            "fixed_points": fps
        },
    )


# ============================================================
# Utilidades
# ============================================================

def print_rule_info(
    rule: BSRule,
    z: int,
):
    """
    Imprime información básica de una regla.
    """

    print(
        f"Regla: {rule.name}"
    )

    print(
        f"Vecinos: {z}"
    )

    fps = fixed_points(
        rule,
        z,
    )

    print(
        "Puntos fijos:"
    )

    for p in fps:

        stability = (
            "estable"
            if p["stable"]
            else "inestable"
        )

        print(
            f"  rho = {p['rho']:.8f}"
            f" | F'(rho) = {p['derivative']:.6f}"
            f" | {stability}"
        )

    ok, info = strong_allee_signature(
        rule,
        z,
    )

    if ok:

        print(
            "\nFirma de Allee fuerte detectada."
        )

        print(
            f"A_mf = {info['A_mf']:.8f}"
        )

        print(
            f"K_mf = {info['K_mf']:.8f}"
        )

    else:

        print(
            "\nNo se detectó una firma "
            "de Allee fuerte."
        )

def activation_probability(
    rho: float | np.ndarray,
    values: frozenset[int],
    z: int,
) -> float | np.ndarray:
    """
    Probabilidad de que el número de vecinos ocupados pertenezca
    al conjunto 'values', suponiendo independencia Bernoulli con
    densidad local rho.

    P(K in values), K ~ Binomial(z, rho)
    """
    rho = np.asarray(rho, dtype=float)

    out = np.zeros_like(rho, dtype=float)

    for k in values:
        if 0 <= k <= z:
            out += (
                comb(z, k)
                * rho**k
                * (1.0 - rho)**(z - k)
            )

    if out.ndim == 0:
        return float(out)

    return out


def consecutive_sets(z: int):
    """
    Genera todos los conjuntos consecutivos no vacíos:

        {0}, {1}, ..., {z},
        {0,1}, {1,2}, ...,
        ...
        {0,...,z}

    También podría agregarse el conjunto vacío si se quisiera.
    """
    for a in range(z + 1):
        for b in range(a, z + 1):
            yield frozenset(range(a, b + 1))


def probability_normalization_error(
    reference_values: frozenset[int],
    candidate_values: frozenset[int],
    z_reference: int,
    z_target: int,
    rho_grid: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """
    Error cuadrático integrado/discretizado entre las funciones
    de activación de la regla de referencia y la candidata.
    """

    p_ref = activation_probability(
        rho_grid,
        reference_values,
        z_reference,
    )

    p_target = activation_probability(
        rho_grid,
        candidate_values,
        z_target,
    )

    diff2 = (p_target - p_ref) ** 2

    if weights is None:
        return float(np.mean(diff2))

    weights = np.asarray(weights, dtype=float)

    if weights.shape != rho_grid.shape:
        raise ValueError(
            "weights debe tener la misma forma que rho_grid"
        )

    weights = weights / weights.sum()

    return float(
        np.sum(weights * diff2)
    )


def scale_count_set_probability(
    values: frozenset[int],
    z_reference: int,
    z_target: int,
    rho_min: float = 0.0,
    rho_max: float = 1.0,
    n_rho: int | None = None,
) -> frozenset[int]:
    """Busca el mínimo del error integrado entre intervalos enteros [a,b].

    No penaliza el centro. Incluye todos los intervalos no vacíos,
    incluso si la referencia es vacía. Gauss-Legendre integra exactamente
    el polinomio de error cuadrático salvo redondeo numérico; n_rho
    permite solicitar más nodos que el mínimo necesario.
    """
    if z_reference < 0 or z_target < 0:
        raise ValueError("Los números de vecinos deben ser no negativos")
    if any(k < 0 or k > z_reference for k in values):
        raise ValueError("Conteos de referencia fuera de rango")
    if not 0 <= rho_min < rho_max <= 1:
        raise ValueError("Se requiere 0 <= rho_min < rho_max <= 1")
    if n_rho is not None and n_rho < 1:
        raise ValueError("n_rho debe ser positivo")

    order = max(z_reference, z_target) + 1
    if n_rho is not None:
        order = max(order, n_rho)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    rho_grid = rho_min + (nodes + 1) * (rho_max - rho_min) / 2
    weights = weights * (rho_max - rho_min) / 2
    p_ref = activation_probability(rho_grid, values, z_reference)
    basis = np.array([
        activation_probability(rho_grid, frozenset([k]), z_target)
        for k in range(z_target + 1)
    ])
    best_bounds = (0, 0)
    best_error = np.inf
    for a in range(z_target + 1):
        p_target = np.zeros_like(rho_grid)
        for b in range(a, z_target + 1):
            p_target += basis[b]
            error = float(np.sum(weights * (p_target - p_ref) ** 2))
            if error < best_error:
                best_error = error
                best_bounds = (a, b)
    a, b = best_bounds
    return frozenset(range(a, b + 1))


def scale_rule_probability(
    rule: BSRule,
    z_reference: int,
    z_target: int,
    rho_min: float = 0.0,
    rho_max: float = 1.0,
    n_rho: int | None = None,
) -> BSRule:
    """
    Normaliza una regla B/S mediante equivalencia aproximada de
    las funciones de probabilidad de nacimiento y supervivencia.
    """

    birth = scale_count_set_probability(
        values=rule.birth,
        z_reference=z_reference,
        z_target=z_target,
        rho_min=rho_min,
        rho_max=rho_max,
        n_rho=n_rho,
    )

    survival = scale_count_set_probability(
        values=rule.survival,
        z_reference=z_reference,
        z_target=z_target,
        rho_min=rho_min,
        rho_max=rho_max,
        n_rho=n_rho,
    )

    return BSRule(
        birth=birth,
        survival=survival,
    )
# ============================================================
# Prueba rápida
# ============================================================

if __name__ == "__main__":

    reference_rule = BSRule.from_iterables(
        birth=[3],
        survival=[2, 3],
    )

    for z in [8, 24, 48]:

        scaled = scale_rule_probability(
            reference_rule,
            z_reference=8,
            z_target=z,
        )

        print(
            f"z={z:2d}: "
            f"{reference_rule.name} -> {scaled.name}"
        )