# inspect_lengths.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import config

child_lengths = []
parent_lengths = []

with open(
    config.CHUNKS_PATH,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        chunk = json.loads(line)

        text_len = len(
            chunk["text"]
        )

        if chunk["is_parent"]:
            parent_lengths.append(text_len)
        else:
            child_lengths.append(text_len)

print("=" * 80)
print("CHILD CHUNKS")
print("=" * 80)

print("Count:", len(child_lengths))
print("Min:", min(child_lengths))
print("Median:", int(np.median(child_lengths)))
print("P90:", int(np.percentile(child_lengths, 90)))
print("P95:", int(np.percentile(child_lengths, 95)))
print("Max:", max(child_lengths))
print("Avg:", int(np.mean(child_lengths)))

print()

print(
    "Greater than MAX_CHILD_CHARS:",
    sum(
        x > config.MAX_CHILD_CHARS
        for x in child_lengths
    )
)

print()

print("=" * 80)
print("PARENT CHUNKS")
print("=" * 80)

print("Count:", len(parent_lengths))
print("Min:", min(parent_lengths))
print("Median:", int(np.median(parent_lengths)))
print("P90:", int(np.percentile(parent_lengths, 90)))
print("P95:", int(np.percentile(parent_lengths, 95)))
print("Max:", max(parent_lengths))
print("Avg:", int(np.mean(parent_lengths)))

print()

largest = sorted(
    child_lengths,
    reverse=True
)[:10]

print("TOP 10 LARGEST CHILD CHUNKS:")

for i, length in enumerate(largest, start=1):
    print(f"{i}. {length}")

print("\nTOP LARGEST CHILD CHUNKS:\n")

largest_chunks = []

with open(
    config.CHUNKS_PATH,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        chunk = json.loads(line)

        if chunk["is_parent"]:
            continue

        largest_chunks.append(
            (
                len(chunk["text"]),
                chunk["id"]
            )
        )

largest_chunks.sort(reverse=True)

for length, chunk_id in largest_chunks[:20]:
    print(
        f"{length:6d} | {chunk_id}"
    )