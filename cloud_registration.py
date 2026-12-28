"""Portable exact registration verification; no change to hashes or frozen period."""
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parent

def _canonical_expected_path(value, absolute=False):
    p = PureWindowsPath(value)
    if absolute:
        # The original frozen registration stores absolute paths under this project.
        # Only the original project prefix is removed, never the relative path.
        parts = p.parts
        if not p.is_absolute() or len(parts) < 5 or parts[3] != "Delta_Exchange":
            raise ValueError("Unexpected registered project path")
        parts = parts[4:]
    else:
        if p.is_absolute() or p.drive:
            raise ValueError("Unexpected absolute model path")
        parts = p.parts
    if not parts or ".." in parts:
        raise ValueError("Invalid registered path")
    return Path(*parts).as_posix()

def _normalized(mapping, transform):
    result = {}
    for original, value in mapping.items():
        key = transform(original)
        if key in result:
            raise ValueError("Duplicate normalized registration path")
        result[key] = value
    return result

def verify_registration(registration):
    from prospective_replay import fingerprints
    current, config = fingerprints() # original registered function and all original internal checks
    expected = registration["fingerprints"]
    if set(current) != set(expected):
        raise ValueError("Registration fingerprint schema differs")
    current_files = _normalized(current["files"], lambda p: Path(p).resolve().relative_to(ROOT).as_posix())
    expected_files = _normalized(expected["files"], lambda p: _canonical_expected_path(p, absolute=True))
    current_models = _normalized(current["models"], _canonical_expected_path)
    expected_models = _normalized(expected["models"], _canonical_expected_path)
    if current_files != expected_files:
        raise ValueError("Registered source/artifact hash set differs")
    if current_models != expected_models:
        missing = sorted(set(expected_models) - set(current_models))
        extra = sorted(set(current_models) - set(expected_models))
        changed = sorted(k for k in expected_models.keys() & current_models.keys() if current_models[k] != expected_models[k])
        raise ValueError(f"Registered model set differs: {len(missing)} missing, {len(extra)} extra, {len(changed)} changed")
    for key in set(expected) - {"files", "models"}:
        if current[key] != expected[key]:
            raise ValueError(f"Registered dependency mismatch: {key}")
    return current, config

def manifest_relative(value):
    """Resolve Windows separators while prohibiting absolute/traversal paths."""
    p = PureWindowsPath(value)
    if p.drive or p.root or not p.parts or ".." in p.parts:
        raise ValueError("Invalid checkpoint manifest relative path")
    return Path(*p.parts)
