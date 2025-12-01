import itertools

from typing import List, Generator

def generate_one_hots(dims) -> List[List[int]]:
    """
    Generate all vectors of length n_slots with exactly '1' identical items placed.
    Each slot can hold at most 1 item.
    """
    one_hots = []
    for positions in itertools.combinations(range(dims), 1):
        vec = [0] * dims
        for pos in positions:
            vec[pos] = 1

        one_hots.append(vec)
    return one_hots


def generate_ones_vectors(
    n_slots, n
) -> Generator[List[int], None, None]:
    """
    Generate all vectors of length n_slots with exactly 'n' identical items placed.
    Each slot can hold at most 1 item.
    """
    for positions in itertools.combinations(range(n_slots), n):
        vec = [0] * n_slots
        for pos in positions:
            vec[pos] = 1
        yield vec

