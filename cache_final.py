import hashlib
from pathlib import Path
import numpy as np

#=========================
# Cache fingerprints
#=========================

def fingerprint(*values):

    digest = hashlib.sha256()
    for value in values:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            payload = array.tobytes()
        elif isinstance(value, bytes):
            payload = value
        else:
            payload = repr(value).encode()
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()

#=========================
# Read and write caches
#=========================

def load_cache(path, key, use_cache=True):

    path = Path(path)
    if not use_cache or not path.exists():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if saved["fingerprint"].item() != key:
            return None
        return {name: saved[name] for name in saved.files if name != "fingerprint"}


def save_cache(path, key, **arrays):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, fingerprint=key, **arrays)
    temporary.replace(path)
