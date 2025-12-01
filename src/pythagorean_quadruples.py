from math import isqrt, gcd
from sympy import isprime
from typing import List, Generator

MAX_D: int = 100


def GeneratePythagoreanQuadruples(
    max_d: int = MAX_D,
) -> Generator[List[int], None, None]:
    D = max_d  # + 1
    D2 = D * D
    for a in range(1, D):
        a2 = a * a
        for b in range(a, D):
            b2 = b * b
            a2b2 = a2 + b2
            if a2b2 > D2:
                break
            for c in range(b, D):
                c2 = c * c
                a2b2c2 = a2b2 + c2
                if a2b2c2 > D2:
                    break

                d = isqrt(a2b2c2)
                d2 = d * d
                if d2 == a2b2c2:
                    yield [a, b, c, d]


def GeneratePrimitivePythagoreanQuadruples(
    max_d: int = MAX_D,
) -> Generator[List[int], None, None]:
    quads = GeneratePythagoreanQuadruples(max_d)
    for q in quads:
        if gcd(q[0], q[1], q[2], q[3]) == 1:
            yield q


if __name__ == "__main__":
    quads = []
    qs = GeneratePrimitivePythagoreanQuadruples(80)
    for q in qs:
        if isprime(q[3]) and len(set(q)) == len(q):
            quads.append(q)

    for q in sorted(quads, key=lambda x: x[3]):
        print(q)
