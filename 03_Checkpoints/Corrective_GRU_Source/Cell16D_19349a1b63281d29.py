# ============================================================
# CELL 16G.0 — VERIFIED TRAINING SOURCE RECOVERY
# ============================================================

from pathlib import Path
import hashlib

print("=" * 75)
print("CELL 16G.0 — TRAINING SOURCE RECOVERY")
print("=" * 75)

history_16G = list(
    get_ipython().user_ns.get("In", [])
)

matches_16G = []

for index, source in enumerate(history_16G):

    if not isinstance(source, str):
        continue

    if (
        "CELL 16D" in source.upper()
        and "GRU(" in source
        and "model.fit(" in source
    ):

        matches_16G.append(
            (index, source)
        )

print("Matching training cells:", len(matches_16G))

if not matches_16G:

    print(
        "Cell 16D source not found in current history."
    )

    print(
        "Please provide the original Cell 16D code."
    )

else:

    for index, source in matches_16G:

        print(
            f"History index: {index} | "
            f"Lines: {len(source.splitlines())}"
        )

    index_16G, source_16G = matches_16G[-1]

    source_hash_16G = hashlib.sha256(
        source_16G.encode("utf-8")
    ).hexdigest()

    source_dir_16G = (
        V3_16F
        / "03_Checkpoints"
        / "Corrective_GRU_Source"
    )

    source_dir_16G.mkdir(
        parents=True,
        exist_ok=True
    )

    source_path_16G = (
        source_dir_16G
        / f"Cell16D_{source_hash_16G[:16]}.py"
    )

    if not source_path_16G.exists():

        source_path_16G.write_text(
            source_16G,
            encoding="utf-8"
        )

    assert source_path_16G.read_text(
        encoding="utf-8"
    ) == source_16G

    print("\nSource recovered: YES")
    print("Source lines:", len(source_16G.splitlines()))
    print("SHA256:", source_hash_16G)
    print("Saved source:", source_path_16G)

    print("\nOriginal models modified: NO")
    print("New training performed: NO")

    print("\nSOURCE RECOVERY: PASSED")

print("=" * 75)