import json
from pathlib import Path
import pickle
from typing import List

import faiss
import numpy as np
import numpy.typing as npt

from generate_test_vectors import (
    DATA_FOLDERNAME,
    FILENAME_TEMPLATE,
    DIMENSIONS,
    RADIUS,
    OFFSET,
)


if __name__ == "__main__":
    pkl_filename = FILENAME_TEMPLATE.format(DIMENSIONS, "pkl")
    pkl_path = Path(DATA_FOLDERNAME) / pkl_filename
    test_vectors: npt.NDArray = []
    if pkl_path.exists():
        with open(pkl_path, "rb") as infile:
            test_vectors = pickle.load(infile)
    else:
        print(f"{pkl_path.stem} file NOT FOUND")
        exit()

    # Check FAISS version
    print("FAISS version:", faiss.__version__)
    cpu_index = faiss.IndexFlatL2(DIMENSIONS)  # L2 distance (Euclidean)

    cpu_index.add(test_vectors)

    # Search for the nearest vectors to the offset: distances should all be RADIUS length squared

    OFFSET_VECTOR = [OFFSET] * DIMENSIONS
    K = 20
    query = np.array([OFFSET_VECTOR], dtype="float32")
    distances, indices = cpu_index.search(query, k=K)

    print("[Cpu] Distances:", distances[0])
    print("[Cpu] Indices:", indices[0])

    if faiss.get_num_gpus() > 0:
        print(f"{faiss.get_num_gpus()} GPU(s) available.")
        gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index)
        print("Index moved to GPU 0. Operations on 'gpu_index' will use the GPU.")
        # Perform a search
        distances, indices = gpu_index.search(query, k=K)  # Find k nearest neighbors
        print("[Gpu] Distances:", distances[0])
        print("[Gpu] Indices:", indices[0])
        for i in indices[0]:
            s = sum(
                [
                    (z[0] - z[1]) * (z[0] - z[1])
                    for z in zip(test_vectors[i], [OFFSET] * DIMENSIONS)
                ]
            )
            print(f"✅ Distance to offset vector ∑: {s} -> {test_vectors[i]}")
