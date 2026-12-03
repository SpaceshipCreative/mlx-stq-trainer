"""Entry writer for the MLX prefix builder: the spec's exl3-frozen-prefix-disk-v1 layout and PrefixWriter semantics
(dsv41/prefix_cuda.py: one binding per directory, exclusive lock, fsync, validate-before-rename, immutable entries,
crash debris refused), reimplemented on numpy (no torch). Key/canonical/entry_name are byte-for-byte the spec's.

Receipt fields beyond the spec's (review F3; dsv41's reader ignores extra receipt fields): producer "mlx-stq",
group_size, group_members_sha256 (sha256 of the sorted entry names of the group), run_id, host_id, engram_source.
Disk guard (review F11): refuse to start below `start_floor_gb` free, stop cleanly below `stop_floor_gb`; never on the
Studio's internal disk unless explicitly allowed.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import socket
import tempfile
from pathlib import Path

import numpy as np

FORMAT = "exl3-frozen-prefix-disk-v1"
PRODUCER = "mlx-stq"
PRODUCERS = ("mlx-stq", "dsv41-cpu")  # Mac producers; never "dsv41-cuda" (the 3090's)
NAMES = ("h", "pre", "kv0", "kv1", "kv2", "kv3")
_DTYPES = {"h": "BF16", "pre": "F32", "kv0": "BF16", "kv1": "BF16", "kv2": "I32", "kv3": "U8"}
_SPEC_DTYPE = {"BF16": "bfloat16", "F32": "float32", "I32": "int32", "U8": "uint8"}
_NP = {"BF16": np.uint16, "F32": np.float32, "I32": np.int32, "U8": np.uint8, "I64": np.int64, "F16": np.float16}


def canonical(value) -> bytes:  # spec dsv41/prefix.py canonical
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def key_metadata(tokens, *, training: bool = True, checkpoint_blocks: bool = True) -> dict:  # spec
    arr = np.asarray(tokens, dtype="<i8").reshape(1, -1)
    return {"shape": list(arr.shape), "training": training, "checkpoint_blocks": checkpoint_blocks,
            "tokens_hex": arr.tobytes().hex()}


def entry_name(tokens, **kw) -> str:  # spec
    return hashlib.sha256(canonical(key_metadata(tokens, **kw))).hexdigest()


def group_members_sha256(token_rows) -> str:
    return hashlib.sha256("\n".join(sorted(entry_name(t) for t in token_rows)).encode()).hexdigest()


class DiskFloor(RuntimeError):
    pass


def free_gb(path) -> float:
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 1e9


def _is_studio() -> bool:
    return "studio" in socket.gethostname().lower()


def _fsync_dir(d: Path):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_durable(path: Path, data: bytes):
    with path.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def save_safetensors(path: Path, arrays: dict):
    """Minimal safetensors writer (numpy has no bf16: BF16 tensors are passed as uint16 bit patterns)."""
    header, offset, blobs = {}, 0, []
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        if a.dtype != _NP[_DTYPES[name]]:
            raise ValueError(f"{name}: dtype {a.dtype} is not the {_DTYPES[name]} storage dtype")
        b = a.tobytes()
        header[name] = {"dtype": _DTYPES[name], "shape": list(a.shape), "data_offsets": [offset, offset + len(b)]}
        offset += len(b)
        blobs.append(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with path.open("wb") as f:
        f.write(len(h).to_bytes(8, "little"))
        f.write(h)
        for b in blobs:
            f.write(b)
        f.flush()
        os.fsync(f.fileno())


def load_safetensors(path: Path) -> dict:
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, t in header.items():
            if name == "__metadata__":
                continue
            f.seek(base + t["data_offsets"][0])
            raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
            out[name] = np.frombuffer(raw, dtype=_NP[t["dtype"]]).reshape(t["shape"])
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class MlxPrefixWriter:
    def __init__(self, directory, binding: dict, *, run_id: str, host_id: str, start_floor_gb=40.0,
                 stop_floor_gb=20.0, allow_studio=False, producer=PRODUCER, producer_class=None):
        self.dir = Path(directory).expanduser()
        if self.dir.is_symlink():
            raise ValueError("prefix cache directory must not be a symlink")
        if _is_studio() and not allow_studio:
            raise ValueError("refusing to write prefix entries on the Studio (review F11: its disk is ~98% full)")
        self.dir.mkdir(parents=True, exist_ok=True)
        if free_gb(self.dir) < start_floor_gb:
            raise DiskFloor(f"{self.dir}: {free_gb(self.dir):.1f} GB free < start floor {start_floor_gb} GB")
        self.stop_floor_gb = stop_floor_gb
        if producer not in PRODUCERS or binding.get("producer") != producer:
            raise ValueError(f"a Mac writer needs producer in {PRODUCERS} and a binding with producer {producer!r}")
        self.producer = producer
        self.binding = json.loads(canonical(binding))
        self.binding_sha256 = hashlib.sha256(canonical(self.binding)).hexdigest()
        self.boundary = self.binding["boundary"]
        self.drop_kv2 = str(self.binding.get("kv2", "stored")).startswith("empty")
        self.run_id, self.host_id = run_id, host_id
        # producer_class: which numerically-distinct producer made the bytes (e.g. "dsv41-cpu/apple-m4-pro"); CPU
        # results differ per chip (Accelerate GEMM order), so measurement rows must share one class (LEARNINGS O12)
        self.producer_class = producer_class
        record = {"format": FORMAT, "binding": self.binding}
        manifest = self.dir / "binding.json"
        with self._lock():
            if manifest.exists():
                if json.loads(manifest.read_bytes()) != record:
                    raise ValueError(f"{self.dir} is bound to a different producer binding; use a fresh directory")
            else:
                if any(p.name != ".lock" for p in self.dir.iterdir()):
                    raise ValueError(f"unbound nonempty prefix cache {self.dir}; use a fresh directory")
                tmp = self.dir / ".binding-pending"
                _write_durable(tmp, canonical(record))
                os.replace(tmp, manifest)
                _fsync_dir(self.dir)

    @contextlib.contextmanager
    def _lock(self):
        path = self.dir / ".lock"
        if path.is_symlink():
            raise ValueError("prefix cache lock must not be a symlink")
        with path.open("a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _valid(self, target: Path, tokens) -> bool:
        e = target / "entry.json"
        p = target / "state.safetensors"
        if not (e.exists() and p.exists()):
            return False
        r = json.loads(e.read_bytes())
        return (r.get("format") == FORMAT and r.get("binding_sha256") == self.binding_sha256
                and r.get("key") == key_metadata(tokens) and r.get("sha256") == _sha256(p)
                and r.get("producer") == self.producer)

    def put(self, tokens, state: dict, *, group_rows, engram_source: dict, numerics: dict | None = None) -> Path:
        """state = {h (uint16 bf16 bits), pre f32, kv0/kv1 (uint16 bf16 bits), kv2 i32, kv3 u8}; group_rows = the
        token rows of the group this entry was produced in (recorded, review F3). numerics: recorded as-is; set
        {"per_sequence": True, ...} only when the bytes are independent of the group (proven, e.g. dsv41-cpu with
        layer_major_step(batched=False)); mixguard then accepts the entry for measurement use at any group size."""
        if free_gb(self.dir) < self.stop_floor_gb:
            raise DiskFloor(f"{self.dir}: below stop floor {self.stop_floor_gb} GB; stopping cleanly")
        arrays = {k: np.ascontiguousarray(state[k]) for k in NAMES}
        if self.drop_kv2:
            arrays["kv2"] = arrays["kv2"][..., :0]
        meta = key_metadata(tokens)
        S = meta["shape"][1]
        kv_ratio = 2 if int(self.boundary) <= 20 else 1
        for k in NAMES:
            exp_len = (S // kv_ratio) if k in ("kv0", "kv1") else S
            if tuple(arrays[k].shape[:2]) != (1, exp_len):
                raise ValueError(
                    f"prefix state {k} shape {tuple(arrays[k].shape[:2])} != expected (1, {exp_len}) "
                    f"(boundary={self.boundary}, kv_ratio={kv_ratio})"
                )
        target = self.dir / entry_name(tokens)
        with self._lock():
            if target.exists():
                if not self._valid(target, tokens):
                    raise ValueError(f"{target} exists without a valid receipt (interrupted write?); inspect by hand")
                old = load_safetensors(target / "state.safetensors")
                for k in NAMES:
                    if old[k].shape != arrays[k].shape or old[k].tobytes() != arrays[k].tobytes():
                        raise ValueError(f"Different computed prefix bytes for an existing exact cache key ({k})")
                return target
            stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.dir))
            try:
                payload = stage / "state.safetensors"
                save_safetensors(payload, arrays)
                back = load_safetensors(payload)
                if any(back[k].tobytes() != arrays[k].tobytes() for k in NAMES):
                    raise ValueError("read-back of the staged entry differs")
                receipt = {"format": FORMAT, "binding_sha256": self.binding_sha256, "key": meta,
                           "sha256": _sha256(payload), "file_bytes": payload.stat().st_size,
                           "tensors": {k: {"shape": list(v.shape), "dtype": _SPEC_DTYPE[_DTYPES[k]],
                                           "bytes": v.nbytes} for k, v in arrays.items()},
                           "producer": self.producer, "boundary": self.boundary,
                           "group_size": len(group_rows), "group_members_sha256": group_members_sha256(group_rows),
                           "run_id": self.run_id, "host_id": self.host_id, "engram_source": engram_source}
                if self.producer_class is not None:
                    receipt["producer_class"] = self.producer_class
                if numerics is not None:
                    receipt["numerics"] = numerics
                _write_durable(stage / "entry.json", canonical(receipt))
                _fsync_dir(stage)
                os.rename(stage, target)
                _fsync_dir(self.dir)
            except BaseException:
                shutil.rmtree(stage, ignore_errors=True)
                raise
        return target
