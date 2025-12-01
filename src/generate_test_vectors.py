import json
import math
from pathlib import Path
import pickle
import itertools
from typing import Dict, List, Generator, Union

import numpy as np
from ones_vectors import generate_one_hots, generate_ones_vectors

DATA_FOLDERNAME: str = "./data"
FILENAME_TEMPLATE: str = "test_vectors_dim_{}_clusters_1.{}"


PYTHAGOREAN_QUADRUPLE = [12, 16, 21, 29]  # a^2 + b^2 + c^2 = d^2
PY_A = PYTHAGOREAN_QUADRUPLE[0]
PY_B = PYTHAGOREAN_QUADRUPLE[1]
PY_C = PYTHAGOREAN_QUADRUPLE[2]
PY_D = PYTHAGOREAN_QUADRUPLE[3]

# Equation of a Hyper-Sphere, in n dimensions, with offset 'o':
#       (d₀ - o)² + (d₁ - o)² + (d₂ - o)² + ... + (dₙ₋₁ - o) = r²

DIMENSIONS: int = 128

OFFSET: float = 1024.0  # Any number >>> RADIUS is good
OFFSET_VECTORS: List[List[float]] = [[OFFSET] * DIMENSIONS] + [
    [z[1] if z[0] == 0 else -1 * z[1] for z in zip(v, [OFFSET] * DIMENSIONS)]
    for v in [x for x in generate_one_hots(DIMENSIONS)]
]


RADIUS: float = PY_D
SEEDS: List[int] = [PY_A, PY_B, PY_C, -PY_A, -PY_B, -PY_C]

# Generate all possible permutations of PY_A, PY_B, PY_C (with negative numbers included)
# that satisfy the equation of the hyper-sphere

PERMUTATIONS_LENGTH: int = 3  # The number of sides in a Pythagorean Quadruple
_v = set(
    v
    for v in itertools.permutations(SEEDS, PERMUTATIONS_LENGTH)
    if sum(v[i] * v[i] for i in range(PERMUTATIONS_LENGTH)) == PY_D * PY_D
)

RADICES: List[List[float]] = [[v[i] for i in range(PERMUTATIONS_LENGTH)] for v in _v]


def estimate_vectors_and_memory(
    dimensions: int = DIMENSIONS,
    permutations_length: int = PERMUTATIONS_LENGTH,
    radices: List[List[float]] = RADICES,
) -> Dict[str, Union[int, float]]:
    """
    Estimate number of vectors and memory footprint for given parameters.

    Parameters
    ----------
    dimensions : int
        Total number of dimensions (n).
    permutations_length : int
        Length of each combination (k).
    radices: int
        All possible permutations of each combination

    Returns
    -------
    dict
        {
            "count": total number of vectors,
            "bytes": memory footprint in bytes,
            "megabytes": memory footprint in MB,
            "gigabytes": memory footprint in GB
        }
    """
    # Number of vectors from generator 1 (singletons)
    count_singletons = (
        math.comb(dimensions, 1) * 2
    )  # Including negative values of radius

    # Number of vectors from generator 2 (k-combinations)
    count_combinations = math.comb(dimensions, permutations_length)

    # Total vectors
    total_vectors = count_singletons + count_combinations * len(radices)

    # Memory footprint (float32 = 4 bytes)
    total_bytes = total_vectors * dimensions * 4

    return {
        "count": total_vectors,
        "bytes": total_bytes,
        "megabytes": total_bytes / (1024**2),
        "gigabytes": total_bytes / (1024**3),
    }


def generate_test_vectors(
    dimensions: int = DIMENSIONS,
    offset: float = OFFSET,
    radius: float = RADIUS,
    n: int = PERMUTATIONS_LENGTH,
    radices: List[List[float]] = RADICES,
) -> Generator[List[float], None, None]:
    one_hots = generate_one_hots(dimensions)
    for one_hot in one_hots:
        vec1 = [offset] * dimensions
        vec2 = [offset] * dimensions

        for i in range(dimensions):
            if one_hot[i]:
                vec1[i] += radius
                vec2[i] -= radius
                break

        yield vec1
        yield vec2

    for ones_vector in generate_ones_vectors(dimensions, n):
        for j in range(len(radices)):
            vec = [offset] * dimensions
            k = 0
            for i in range(dimensions):
                if ones_vector[i]:
                    vec[i] += radices[j][k]
                    k += 1
                    if k >= n:
                        break
            yield vec


if __name__ == "__main__":
    # for p in range(3, 8):
    #     dimensions = 1 << p
    #     sizing = estimate_vectors_and_memory(dimensions, PERMUTATIONS_LENGTH, RADICES)
    #     print(
    #         f"Dimensions: {dimensions} Count: {sizing['count']:,}, Memory {sizing['gigabytes']:.2f} gigabytes."
    #     )

    sizing = estimate_vectors_and_memory(DIMENSIONS, PERMUTATIONS_LENGTH, RADICES)
    print(f"Saving {sizing['count']:,} test vectors with {DIMENSIONS} dimensions.")
    print(f"Hyper-sphere with radius {RADIUS} and center at {[OFFSET] * DIMENSIONS}")
    print(f"Estimated memory footprint {sizing['gigabytes']:.2f} gigabytes")

    np_arr = np.empty((sizing["count"], DIMENSIONS), dtype=np.float32)

    gen = generate_test_vectors(
        DIMENSIONS, OFFSET, RADIUS, PERMUTATIONS_LENGTH, RADICES
    )

    for i, vec in enumerate(gen):
        np_arr[i] = vec

    print("saving pkl file")
    pkl_filename = FILENAME_TEMPLATE.format(DIMENSIONS, "pkl")
    pkl_path = Path(DATA_FOLDERNAME) / pkl_filename
    with open(pkl_path, "wb") as outfile:
        pickle.dump(np_arr, outfile)

    print("Done")
