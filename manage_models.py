#!/usr/bin/env python3
"""manage_models.py: keep a model library folder in sync with models.json.

Run with no arguments for usage. Standard library only (Python 3.8+); downloads
go through the `hf` CLI. See USAGE below for commands.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

USAGE = """\
manage_models.py: keep a model library folder in sync with models.json

Usage:
  ./manage_models.py list
        Show the models in the library: format, quantization, size, context,
        KV cache and whether each download is complete.
  ./manage_models.py sync [NAME ...] [--verify]
        Make every configured model (or just NAME) complete: download models
        that aren't there, re-download missing or wrong-sized files.
        --verify also checks every file's SHA-256 (reads it all back; slow).
  ./manage_models.py add REPO [--name NAME] [--include PATTERN ...]
                               [--revision REV] [--note TEXT] [--sync]
        Add a Hugging Face repo to models.json, pinned to its latest version
        (or REV). --include limits it to matching files. --sync downloads it.
  ./manage_models.py remove NAME [--delete]
        Remove NAME from models.json. Its files stay unless you add --delete,
        which lists them and asks before deleting.
  ./manage_models.py update [NAME ...] [--check]
        Move configured models to their newest version on Hugging Face. Each
        new version downloads into its own folder; old versions are kept.
        --check only reports what's newer.
  ./manage_models.py migrate [--dry-run]
        Rename unversioned model folders (e.g. Qwen3.8-27B) to the versioned
        scheme (Qwen3.8-27B@2026-11-07-3756181).
  ./manage_models.py path NAME
        Print the folder of NAME's pinned version (used by convert_models.sh).

Folders are named NAME@DATE-COMMIT: the date the version was published on
Hugging Face and the first 7 characters of its commit.

Options for every command:
  --dest DIR      model library folder (default: this script's folder,
                  or $MODELS_DEST)
  --config FILE   config file (default: models.json in the library folder)

Examples:
  ./manage_models.py list
  ./manage_models.py sync
  ./manage_models.py sync Qwen3.8-27B --verify
  ./manage_models.py add Qwen/Qwen3.8-8B
  ./manage_models.py add unsloth/GLM-5.3-Flash-GGUF --name GLM-5.3-Flash-Q3 \\
      --include 'UD-Q3_K_XL/*' --include 'mmproj-F16.gguf'
  ./manage_models.py remove Qwen3.8-8B --delete
  ./manage_models.py update --check
"""

HF = "https://huggingface.co"
SCRIPT_DIR = Path(__file__).resolve().parent
FOLDER_RE = re.compile(r"^(?P<name>.+)@(?P<date>\d{4}-\d{2}-\d{2})-(?P<short>[0-9a-f]{7})$")
NAME_BAD = re.compile(r'[<>:"/\\|?*@\x00-\x1f]')
SKIP_TOP = {"#recycle", "@eaDir", "$RECYCLE.BIN", "System Volume Information", "converted", "__pycache__"}
OWN_FILES = {"SOURCE.json", "SOURCE.txt"}  # written by this script
LINEAR_LAYERS = {"linear_attention", "linear", "mamba", "mamba2", "recurrent", "rwkv", "conv", "kda"}


# --------------------------------------------------------------------- output


class C:
    on = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    @staticmethod
    def wrap(code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if C.on else s

    bold = staticmethod(lambda s: C.wrap("1", s))
    dim = staticmethod(lambda s: C.wrap("2", s))
    green = staticmethod(lambda s: C.wrap("32", s))
    yellow = staticmethod(lambda s: C.wrap("33", s))
    red = staticmethod(lambda s: C.wrap("31", s))


class Fail(Exception):
    """A user-facing error: printed without a traceback."""


def warn(msg: str) -> None:
    print(C.yellow("warning: ") + msg, file=sys.stderr)


def fmt_bytes(n: float | None) -> str:
    if n is None:
        return "-"

    if n >= 1e12:
        return f"{n / 1e12:.2f} TB"

    if n >= 1e9:
        return f"{n / 1e9:.1f} GB"

    if n >= 1e6:
        return f"{n / 1e6:.0f} MB"

    return f"{n / 1e3:.0f} KB"


def fmt_params(n: float | None) -> str:
    if not n:
        return "-"

    if n >= 1e12:
        return f"{n / 1e12:.2f}T"

    if n >= 1e11:
        return f"{n / 1e9:.0f}B"

    if n >= 1e9:
        return f"{n / 1e9:.1f}B"

    return f"{n / 1e6:.0f}M"


def fmt_ctx(n: int | None) -> str:
    if not n:
        return "-"

    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20}M"

    if n >= 1024:
        return f"{n // 1024}K"

    return str(n)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------- config


def folder_name(m: dict) -> str:
    return f"{m['name']}@{m['date']}-{m['revision'][:7]}"


def check_name(name: str) -> None:
    if not name or NAME_BAD.search(name) or name.startswith(".") or name.rstrip(" .") != name:
        raise Fail(
            f"'{name}' can't be used as a model name: avoid @ and the characters <>:\"/\\|?*, and don't start with a dot or end with a space or dot."
        )


class Config:
    def __init__(self, path: Path):
        self.path = path

        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise Fail(f"{path} is not valid JSON: {e}") from None
        else:
            data = {"models": []}

        self.data = data
        self.models: list = data.setdefault("models", [])

        seen = set()
        for m in self.models:
            for key in ("name", "repo", "revision", "date"):
                if not m.get(key):
                    raise Fail(f"{path}: an entry is missing '{key}': {json.dumps(m)}")

            if m["name"] in seen:
                raise Fail(f"{path}: the name '{m['name']}' appears twice")

            seen.add(m["name"])

    def get(self, name: str) -> dict | None:
        return next((m for m in self.models if m["name"] == name), None)

    def need(self, name: str) -> dict:
        m = self.get(name)
        if not m:
            names = ", ".join(x["name"] for x in self.models) or "(none)"
            raise Fail(f"no model named '{name}' in {self.path.name}. Configured: {names}")

        return m

    def select(self, names: list) -> list:
        return [self.need(n) for n in names] if names else list(self.models)

    def save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


# ------------------------------------------------------------- Hugging Face


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()

    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    try:
        return Path(os.environ.get("HF_TOKEN_PATH", home / "token")).read_text().strip() or None
    except OSError:
        return None


def api_get(path: str):
    req = urllib.request.Request(HF + path, headers={"User-Agent": "manage_models.py"})
    tok = hf_token()
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")

    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise Fail(
                f"Hugging Face refused access ({e.code}) to {path}. If the model is gated, "
                "accept its license on the model page and log in with: hf auth login"
            ) from None

        if e.code == 404:
            raise Fail(f"not found on Hugging Face: {path} (check the repo name and revision)") from None

        raise Fail(f"Hugging Face error {e.code} for {path}") from None
    except urllib.error.URLError as e:
        raise Fail(f"can't reach huggingface.co: {e.reason}") from None


def repo_files(repo: str, revision: str) -> tuple[str, dict]:
    """Return (commit sha, {path: {size, sha256 | git_sha1}}) for a repo revision."""

    rev = urllib.parse.quote(revision, safe="")
    info = api_get(f"/api/models/{repo}/revision/{rev}?blobs=true")
    files = {}
    for s in info.get("siblings", []):
        lfs = s.get("lfs")
        if lfs:
            files[s["rfilename"]] = {"size": lfs.get("size", s.get("size")), "sha256": lfs["sha256"]}
        else:
            files[s["rfilename"]] = {"size": s.get("size"), "git_sha1": s.get("blobId")}

    return info["sha"], files


def commit_date(repo: str, sha: str) -> str:
    commits = api_get(f"/api/models/{repo}/commits/{sha}")
    if not commits:
        raise Fail(f"no commit history for {repo} at {sha}")

    return commits[0]["date"][:10]


def select_files(files: dict, include: list | None) -> dict:
    if not include:
        return dict(files)

    pats = [p + "*" if p.endswith("/") else p for p in include]
    return {f: e for f, e in files.items() if any(fnmatch.fnmatch(f, p) for p in pats)}


def describe_tree(files: dict) -> str:
    """Summarize a repo's top-level folders, to help pick --include patterns."""

    groups: dict = {}
    for f, e in files.items():
        top = f.split("/", 1)[0] + "/" if "/" in f else "(top level)"
        n, size = groups.get(top, (0, 0))
        groups[top] = (n + 1, size + (e["size"] or 0))

    return "\n".join(f"    {top:30s} {n:4d} files  {fmt_bytes(size):>9s}" for top, (n, size) in sorted(groups.items()))


# ------------------------------------------------------------- local files


def walk_files(folder: Path) -> dict:
    """{relative posix path: size} for files under folder, skipping .cache/."""

    out = {}
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d != ".cache"]

        for n in names:
            p = Path(root) / n
            try:
                out[p.relative_to(folder).as_posix()] = p.stat().st_size
            except OSError:
                pass

    return out


def hash_file(path: Path, entry: dict, label: str) -> bool:
    size = entry["size"] or 0
    if entry.get("sha256"):
        h, want = hashlib.sha256(), entry["sha256"]
    else:
        h, want = hashlib.sha1(), entry.get("git_sha1")
        h.update(b"blob %d\0" % size)

    done = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break

            h.update(chunk)
            done += len(chunk)
            if sys.stdout.isatty() and size > 256 << 20:
                print(f"\r    hashing {label} {done * 100 // size:3d}%", end="", flush=True)

    if sys.stdout.isatty() and size > 256 << 20:
        print("\r" + " " * (len(label) + 20) + "\r", end="")

    return want is None or h.hexdigest() == want


def read_source(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "SOURCE.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def unversioned_commit(folder: Path) -> str | None:
    """Commit held by an unversioned folder: from SOURCE.txt, else hf's own records."""

    try:
        m = re.search(r"commit:\s*([0-9a-f]{40})", (folder / "SOURCE.txt").read_text())
        if m:
            return m.group(1)
    except OSError:
        pass

    counts: dict = {}
    for meta in (folder / ".cache" / "huggingface" / "download").rglob("*.metadata"):
        try:
            sha = meta.read_text().split("\n", 1)[0].strip()
        except OSError:
            continue

        if re.fullmatch(r"[0-9a-f]{40}", sha):
            counts[sha] = counts.get(sha, 0) + 1

    return max(counts, key=counts.get) if counts else None


# --------------------------------------------------------------------- sync


def sync_model(dest: Path, m: dict, verify: bool) -> bool:
    folder = dest / folder_name(m)

    print(C.bold(f"==> {m['name']}") + f"  {m['repo']} @ {m['date']} {m['revision'][:7]}")
    print(f"    {folder}")

    sha, files = repo_files(m["repo"], m["revision"])
    files = select_files(files, m.get("include"))
    if not files:
        print(C.red("    no files in the repo match include patterns ") + json.dumps(m.get("include")))
        return False

    total = sum(e["size"] or 0 for e in files.values())
    folder.mkdir(parents=True, exist_ok=True)
    local = walk_files(folder)

    missing = [f for f in files if f not in local]
    wrong = [f for f in files if f in local and local[f] != files[f]["size"]]
    corrupt: list = []
    if verify:
        todo = [f for f in files if f in local and f not in wrong]
        for i, f in enumerate(todo, 1):
            if not hash_file(folder / f, files[f], f"{f} ({i}/{len(todo)})"):
                corrupt.append(f)

    bad = missing + wrong + corrupt

    print(f"    {len(files)} files, {fmt_bytes(total)}: ", end="")
    if not bad:
        print(C.green("complete" + (", all hashes match" if verify else "")))
    else:
        parts = [f"{len(x)} {label}" for x, label in ((missing, "missing"), (wrong, "wrong size"), (corrupt, "hash mismatch")) if x]
        print(C.yellow(", ".join(parts)))

    if bad:
        need = sum(files[f]["size"] or 0 for f in bad)
        free = shutil.disk_usage(folder).free
        if need > free:
            print(C.red(f"    need {fmt_bytes(need)} but only {fmt_bytes(free)} is free on that drive"))
            return False

        print(f"    downloading {len(bad)} files ({fmt_bytes(need)})")

        meta_dir = folder / ".cache" / "huggingface" / "download"
        for f in bad:
            # hf skips files its records say are done, even if they were truncated
            # or edited since, so clear both the file and its record first.
            for p in (folder / f, meta_dir / (f + ".metadata")):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass

        if not shutil.which("hf"):
            raise Fail("hf not found on PATH (install it, or open a new terminal)")

        cmd = ["hf", "download", m["repo"], *bad, "--revision", m["revision"], "--local-dir", str(folder)]
        if subprocess.run(cmd).returncode != 0:
            print(C.red("    hf download failed; run sync again to retry"))
            return False

        local = walk_files(folder)
        still = [f for f in bad if local.get(f) != files[f]["size"]]
        if not still and verify:
            still = [f for f in bad if not hash_file(folder / f, files[f], f)]

        if still:
            print(C.red(f"    {len(still)} files still incomplete after download: ") + ", ".join(still[:5]))
            return False

        print(C.green("    complete"))

    old = read_source(folder) or {}
    verified = now_iso() if verify else (old.get("verified") if not bad else None)

    source = {
        "repo": m["repo"],
        "revision": sha,
        "date": m["date"],
        "include": m.get("include"),
        "synced": now_iso(),
        "verified": verified,
        "files": files,
    }
    (folder / "SOURCE.json").write_text(json.dumps(source, indent=1) + "\n", encoding="utf-8")

    try:
        (folder / "SOURCE.txt").unlink()  # SOURCE.json replaces it
    except FileNotFoundError:
        pass

    extras = sorted(f for f in walk_files(folder) if f not in files and f not in OWN_FILES)
    if extras:
        size = sum(local.get(f, 0) for f in extras)
        print(C.dim(f"    {len(extras)} extra files not part of this model ({fmt_bytes(size)}), left alone:"))

        for f in extras[:8]:
            print(C.dim(f"      {f}"))

        if len(extras) > 8:
            print(C.dim(f"      ... and {len(extras) - 8} more"))

    return True


# ------------------------------------------------------------- model info


def ctx_of(cfg: dict) -> int | None:
    return cfg.get("max_position_embeddings") or cfg.get("max_sequence_length") or cfg.get("seq_length")


def kv_layers(layer_types, n_layers, interval) -> tuple[int, int]:
    """(full attention layers, sliding window layers); linear layers have no KV cache."""

    if isinstance(layer_types, list) and layer_types:
        attn = [t for t in layer_types if t not in LINEAR_LAYERS]
        sliding = sum(1 for t in attn if "sliding" in t or "local" in t)
        return len(attn) - sliding, sliding

    if interval and n_layers:
        return n_layers // interval, 0

    return n_layers or 0, 0


def kv_bytes(info: dict, tokens: int | None) -> float | None:
    """f16 KV cache bytes for one sequence of `tokens` tokens."""

    if not tokens or not info.get("kv_per_layer"):
        return None

    win = info.get("window") or tokens
    elems = info["kv_full"] * tokens + info["kv_sliding"] * min(tokens, win)
    return elems * info["kv_per_layer"] * 2


def kv_from_config(tc: dict) -> dict:
    n = tc.get("num_hidden_layers")
    full, sliding = kv_layers(tc.get("layer_types"), n, tc.get("full_attention_interval"))

    if tc.get("kv_lora_rank"):  # MLA: one compressed latent per token per layer
        per = tc["kv_lora_rank"] + (tc.get("qk_rope_head_dim") or 0) + (tc.get("index_head_dim") or 0)
    else:
        heads = tc.get("num_attention_heads") or 0
        kvh = tc.get("num_key_value_heads") or heads
        hd = tc.get("head_dim") or ((tc.get("hidden_size") or 0) // heads if heads else 0)
        per = 2 * kvh * hd

    return {"kv_full": full, "kv_sliding": sliding, "kv_per_layer": per, "window": tc.get("sliding_window")}


AUX_SUFFIXES = (".scales", ".biases", "_scale_inv", ".weight_scale", ".input_scale", ".qzeros", ".g_idx")
DTYPE_LABEL = {"BF16": "BF16", "F16": "FP16", "F32": "FP32", "F8_E4M3": "FP8", "F8_E5M2": "FP8 e5m2"}


def safetensors_info(folder: Path, cfg: dict) -> dict:
    mlx_q = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else None
    qc = cfg.get("quantization_config") or {}
    bits = (mlx_q or {}).get("bits") or qc.get("bits") or qc.get("w_bit")
    by_dtype: dict = {}
    params = 0.0

    for f in sorted(folder.glob("*.safetensors")):
        try:
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                if n > 200 << 20:
                    continue

                header = json.loads(fh.read(n))
        except (OSError, ValueError, struct.error):
            continue

        for name, t in header.items():
            if name == "__metadata__":
                continue

            a, b = t["data_offsets"]
            by_dtype[t["dtype"]] = by_dtype.get(t["dtype"], 0) + (b - a)

            if name.endswith(AUX_SUFFIXES):
                continue

            count = math.prod(t["shape"]) if t["shape"] else 1
            if t["dtype"] in ("U32", "I32") and bits:
                count = count * 32 / bits  # packed low-bit weights

            params += count

    if mlx_q:
        quant = f"MLX {mlx_q.get('bits')}-bit"
        fmt = "MLX"
    elif qc.get("quant_method") and qc["quant_method"] not in ("fp8",):
        quant = qc["quant_method"].upper() + (f" {bits}-bit" if bits else "")
        fmt = "safetensors"
    else:
        main = max(by_dtype, key=by_dtype.get) if by_dtype else None
        quant = DTYPE_LABEL.get(main, main or "-")
        fmt = "safetensors"

    return {"format": f"{fmt} {quant}" if fmt != "MLX" else quant, "params": params or None}


def model_info_from_config(folder: Path) -> dict | None:
    try:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    tc = cfg.get("text_config") or cfg.get("llm_config") or cfg
    info = safetensors_info(folder, cfg)
    moe = any((tc.get(k) or 0) > 1 for k in ("num_experts", "n_routed_experts", "num_local_experts"))
    vision = bool(cfg.get("vision_config"))

    info.update(kv_from_config(tc))
    info.update(ctx=ctx_of(tc) or ctx_of(cfg), type=("MoE" if moe else "dense") + ("+vision" if vision else ""))

    return info


# GGUF ------------------------------------------------------------------

GGUF_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGUF_FTYPE = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
}
QUANT_IN_NAME = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?(?:I?Q\d_[A-Z0-9]+(?:_[A-Z]+)?|BF16|F16|F32|MXFP4\w*|TQ\d_\d))(?=[-_.]|$)")
SPLIT_RE = re.compile(r"^(?P<base>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$")


def _gguf_read(f, fmt: str):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def _gguf_str(f) -> str:
    (n,) = _gguf_read(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def _gguf_value(f, t: int):
    if t == 8:
        return _gguf_str(f)

    if t == 9:
        et, n = _gguf_read(f, "IQ")
        if et in GGUF_SCALAR:
            size = struct.calcsize(GGUF_SCALAR[et])

            if n <= 4096:
                return list(_gguf_read(f, f"{n}{GGUF_SCALAR[et]}"))

            f.seek(n * size, 1)  # big numeric arrays (token scores etc.)
            return None

        for _ in range(n):  # strings (vocab) or nested arrays: skip
            _gguf_value(f, et)

        return None

    return _gguf_read(f, GGUF_SCALAR[t])[0]


def gguf_header(path: Path) -> tuple[dict, int] | None:
    """(metadata, parameter count) from a GGUF file's header."""

    try:
        with open(path, "rb", buffering=1 << 20) as f:
            if f.read(4) != b"GGUF":
                return None

            (version,) = _gguf_read(f, "I")
            if version < 2:
                return None

            n_tensors, n_kv = _gguf_read(f, "QQ")

            meta = {}
            for _ in range(n_kv):
                key = _gguf_str(f)
                (t,) = _gguf_read(f, "I")
                meta[key] = _gguf_value(f, t)

            params = 0
            for _ in range(n_tensors):
                _gguf_str(f)
                (nd,) = _gguf_read(f, "I")
                dims = _gguf_read(f, f"{nd}Q")
                _gguf_read(f, "IQ")
                params += math.prod(dims)

            return meta, params
    except (OSError, struct.error, KeyError, UnicodeDecodeError):
        return None


def gguf_groups(folder: Path) -> dict:
    """{display name: [shard paths]} for model GGUFs (not mmproj) under folder."""

    groups: dict = {}
    for p in sorted(folder.rglob("*.gguf")):
        if ".cache" in p.relative_to(folder).parts or p.name.lower().startswith("mmproj"):
            continue

        m = SPLIT_RE.match(p.name)
        key = str(p.relative_to(folder).parent / (m.group("base") if m else p.stem))
        groups.setdefault(key, []).append(p)

    return groups


def gguf_info(key: str, shards: list, vision: bool) -> dict:
    first = gguf_header(shards[0])
    if not first:
        return {"format": "GGUF ?"}

    meta, params = first

    for p in shards[1:]:
        h = gguf_header(p)
        params += h[1] if h else 0

    arch = meta.get("general.architecture", "")
    g = lambda k: meta.get(f"{arch}.{k}")

    m = QUANT_IN_NAME.search(Path(key).name)
    quant = m.group(1).upper() if m else GGUF_FTYPE.get(meta.get("general.file_type"), "?")

    blocks = g("block_count") or 0
    kvh, heads = g("attention.head_count_kv"), g("attention.head_count")
    head0 = max(heads) if isinstance(heads, list) else heads
    lora = g("attention.kv_lora_rank")

    if isinstance(kvh, list):
        attn_layers = [h for h in kvh if h]
        full = len(attn_layers)
        kvh = max(attn_layers) if attn_layers else 0
    else:
        full = blocks // g("full_attention_interval") if g("full_attention_interval") else blocks

    if lora:
        per = lora + (g("rope.dimension_count") or 0)
    else:
        kl = g("attention.key_length") or ((g("embedding_length") or 0) // head0 if head0 else 0)
        per = (kvh or 0) * (kl + (g("attention.value_length") or kl))

    moe = (g("expert_count") or 0) > 1

    return {
        "format": f"GGUF {quant}",
        "params": params or None,
        "ctx": g("context_length"),
        "type": ("MoE" if moe else "dense") + ("+vision" if vision else ""),
        "kv_full": full,
        "kv_sliding": 0,
        "kv_per_layer": per,
        "size": sum(p.stat().st_size for p in shards),
    }


def describe_folder(folder: Path) -> list:
    """One info dict per model found in folder (a GGUF folder can hold several quants)."""

    groups = gguf_groups(folder)
    if groups:
        vision = any(p.name.lower().startswith("mmproj") for p in folder.rglob("*.gguf") if ".cache" not in p.relative_to(folder).parts)
        return [gguf_info(k, v, vision) for k, v in groups.items()]

    info = model_info_from_config(folder)
    return [info] if info else [{}]


# --------------------------------------------------------------------- list


def completeness(folder: Path, src: dict | None) -> tuple[str, str]:
    """(status text, color) for a managed folder."""

    if not src:
        return "unchecked: run sync", "yellow"

    local = walk_files(folder)
    files = src.get("files", {})
    bad = [f for f, e in files.items() if local.get(f) != e.get("size")]
    if bad:
        size = sum(files[f].get("size") or 0 for f in bad)
        return f"incomplete: {len(bad)} of {len(files)} files ({fmt_bytes(size)})", "yellow"

    if src.get("verified"):
        return f"complete, verified {src['verified'][:10]}", "green"

    return "complete", "green"


def cmd_list(cfg: Config, dest: Path, args) -> int:
    pinned = {folder_name(m): m for m in cfg.models}
    names = {m["name"]: m for m in cfg.models}
    rows = []

    def add_rows(folder: Path, model: str, version: str, status: str, color: str):
        infos = describe_folder(folder)
        total = sum(walk_files(folder).values())
        for i, info in enumerate(infos):
            size = info.get("size") if len(infos) > 1 else total
            rows.append(
                {
                    "model": model if i == 0 else "",
                    "version": version if i == 0 else "",
                    "format": info.get("format", "-"),
                    "params": fmt_params(info.get("params")),
                    "type": info.get("type", "-"),
                    "ctx": fmt_ctx(info.get("ctx")),
                    "kv32": fmt_bytes(kv_bytes(info, 32768)) if (info.get("ctx") or 0) >= 32768 else "-",
                    "kvmax": fmt_bytes(kv_bytes(info, info.get("ctx"))),
                    "size": fmt_bytes(size),
                    "status": status if i == 0 else "",
                    "color": color,
                    "bytes": total if i == 0 else 0,
                }
            )

    entries = sorted(p for p in dest.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in SKIP_TOP)
    for p in entries:
        mm = FOLDER_RE.match(p.name)
        if p.name in pinned:
            status, color = completeness(p, read_source(p))
            add_rows(p, mm.group("name"), f"{mm.group('date')} {mm.group('short')}", status, color)
        elif mm:
            label = "old version" if mm.group("name") in names else "not in config"
            add_rows(p, mm.group("name"), f"{mm.group('date')} {mm.group('short')}", label, "dim")
        elif p.name in names:
            add_rows(p, p.name, "?", "unversioned: run migrate", "yellow")
        else:
            add_rows(p, p.name, "", "not in config", "dim")

    present = {p.name for p in entries}
    for fname, m in pinned.items():
        if fname not in present and m["name"] not in present:
            rows.append(
                {
                    "model": m["name"],
                    "version": f"{m['date']} {m['revision'][:7]}",
                    "format": "",
                    "params": "",
                    "type": "",
                    "ctx": "",
                    "kv32": "",
                    "kvmax": "",
                    "size": "",
                    "status": "not downloaded: run sync",
                    "color": "yellow",
                    "bytes": 0,
                }
            )

    converted = dest / "converted"
    if converted.is_dir():
        for p in sorted(x for x in converted.iterdir() if x.is_dir() and not x.name.startswith(".")):
            if p.name.endswith(".partial"):  # convert_models.sh was interrupted
                add_rows(p, "converted/" + p.name, "", "interrupted: rerun convert", "yellow")
                continue

            mm = FOLDER_RE.match(p.name)
            version = f"{mm.group('date')} {mm.group('short')}" if mm else ""
            add_rows(p, "converted/" + (mm.group("name") if mm else p.name), version, "local build", "dim")

    if not rows:
        print(f"No models in {dest}. Add one with: ./manage_models.py add REPO")
        return 0

    cols = [
        ("model", "MODEL", "<"),
        ("version", "VERSION", "<"),
        ("format", "FORMAT", "<"),
        ("params", "PARAMS", ">"),
        ("type", "TYPE", "<"),
        ("ctx", "CONTEXT", ">"),
        ("kv32", "KV@32K", ">"),
        ("kvmax", "KV@MAX", ">"),
        ("size", "SIZE", ">"),
        ("status", "STATUS", "<"),
    ]
    width = {k: max(len(h), *(len(r[k]) for r in rows)) for k, h, _ in cols}
    line = lambda vals: "  ".join(f"{v:{a}{width[k]}}" for (k, _, a), v in zip(cols, vals)).rstrip()

    print(C.bold(line([h for _, h, _ in cols])))
    print(C.dim("  ".join("─" * width[k] for k, _, _ in cols)))

    for r in rows:
        text = line([r[k] for k, _, _ in cols])
        if r["status"]:
            head, _, _ = text.rpartition(r["status"])
            text = head + getattr(C, r["color"])(r["status"])

        print(text)

    total = sum(r["bytes"] for r in rows)
    usage = shutil.disk_usage(dest)

    print()
    print(f"{fmt_bytes(total)} of models; {fmt_bytes(usage.free)} free of {fmt_bytes(usage.total)} on {dest}")
    print(
        C.dim(
            "KV = estimated f16 KV cache for one sequence at 32K tokens and at the model's maximum "
            "context. Linear-attention layers keep a fixed-size state and aren't counted."
        )
    )

    return 0


# ----------------------------------------------------------------- commands


def cmd_sync(cfg: Config, dest: Path, args) -> int:
    models = cfg.select(args.names)
    if not models:
        print(f"No models configured in {cfg.path}. Add one with: ./manage_models.py add REPO")
        return 0

    failed = []
    for m in models:
        try:
            ok = sync_model(dest, m, args.verify)
        except Fail as e:
            print(C.red(f"    {e}"))
            ok = False

        if not ok:
            failed.append(m["name"])

        print()

    if failed:
        print(C.red(f"{len(failed)} of {len(models)} models not complete: ") + ", ".join(failed))
        return 1

    print(C.green(f"All {len(models)} models complete."))

    return 0


def cmd_add(cfg: Config, dest: Path, args) -> int:
    repo = args.repo.strip("/")
    if repo.startswith(HF):
        repo = repo[len(HF) :].strip("/")

    if repo.count("/") != 1:
        raise Fail(f"'{args.repo}' doesn't look like a repo id (owner/name)")

    name = args.name or repo.split("/")[1]
    check_name(name)

    if cfg.get(name):
        raise Fail(f"'{name}' is already in {cfg.path.name}. Use --name to pick another name.")

    include = [p for group in (args.include or []) for p in group] or None
    sha, files = repo_files(repo, args.revision or "main")
    chosen = select_files(files, include)
    if not chosen:
        raise Fail(f"no files in {repo} match {include}. The repo contains:\n{describe_tree(files)}")

    m = {"name": name, "repo": repo, "revision": sha, "date": commit_date(repo, sha)}
    if include:
        m["include"] = include

    if args.note:
        m["note"] = args.note

    cfg.models.append(m)
    cfg.save()

    size = sum(e["size"] or 0 for e in chosen.values())
    print(f"Added {name}: {repo} @ {m['date']} {sha[:7]}, {len(chosen)} files, {fmt_bytes(size)}")
    print(f"  folder: {dest / folder_name(m)}")

    if args.sync:
        print()
        return 0 if sync_model(dest, m, False) else 1

    print(f"Download it with: ./manage_models.py sync {name}")

    return 0


def model_folders(dest: Path, name: str) -> list:
    out = [
        p for p in dest.iterdir() if p.is_dir() and ((FOLDER_RE.match(p.name) and FOLDER_RE.match(p.name).group("name") == name) or p.name == name)
    ]
    return sorted(out)


def cmd_remove(cfg: Config, dest: Path, args) -> int:
    m = cfg.get(args.name)
    if m:
        cfg.models.remove(m)
        cfg.save()
        print(f"Removed {args.name} from {cfg.path.name}.")
    elif not args.delete:
        cfg.need(args.name)  # raises with the list of names

    folders = model_folders(dest, args.name)
    if not folders:
        print("No folders for it in the library.")
        return 0

    sizes = [sum(walk_files(p).values()) for p in folders]
    if not args.delete:
        print("Its files are still in the library (delete them with --delete):")

        for p, s in zip(folders, sizes):
            print(f"  {fmt_bytes(s):>9s}  {p}")

        return 0

    print("These folders will be deleted:")

    for p, s in zip(folders, sizes):
        print(f"  {fmt_bytes(s):>9s}  {p}")

    if not sys.stdin.isatty():
        raise Fail("not deleting: no terminal to confirm on")

    prompt = f"Delete {len(folders)} folders ({fmt_bytes(sum(sizes))})? [y/N] "
    if input(prompt).strip().lower() not in ("y", "yes"):
        print("Nothing deleted.")
        return 0

    for p in folders:
        shutil.rmtree(p)
        print(f"  deleted {p}")

    return 0


def cmd_update(cfg: Config, dest: Path, args) -> int:
    models = cfg.select(args.names)
    rc = 0

    for m in models:
        sha, files = repo_files(m["repo"], m.get("branch", "main"))
        if sha == m["revision"]:
            print(f"{m['name']}: up to date ({m['date']} {sha[:7]})")
            continue

        date = commit_date(m["repo"], sha)
        new = dict(m, revision=sha, date=date)
        chosen = select_files(files, m.get("include"))
        size = sum(e["size"] or 0 for e in chosen.values())
        print(f"{m['name']}: newer version {date} {sha[:7]} (pinned {m['date']} {m['revision'][:7]}), {len(chosen)} files, {fmt_bytes(size)}")

        if args.check:
            continue

        if not chosen:
            print(C.red(f"  the new version has no files matching {m.get('include')}; not updating"))
            rc = 1
            continue

        old_folder = folder_name(m)
        m.update(revision=sha, date=date)
        cfg.save()

        print(f"  pinned to the new version; the old folder {old_folder} is kept")

        if not sync_model(dest, new, False):
            rc = 1

    return rc


def cmd_migrate(cfg: Config, dest: Path, args) -> int:
    did = 0
    for m in cfg.models:
        old = dest / m["name"]
        if not old.is_dir():
            continue

        sha = unversioned_commit(old)
        if not sha:
            warn(f"{old}: can't tell which version it holds (no SOURCE.txt or hf records); skipped")
            continue

        date = m["date"] if sha == m["revision"] else commit_date(m["repo"], sha)
        target = dest / f"{m['name']}@{date}-{sha[:7]}"
        if target.exists():
            warn(f"{target.name} already exists; left {old.name} as is")
            continue

        note = "" if sha == m["revision"] else C.yellow(f"  (not the pinned version {m['revision'][:7]})")
        print(f"{'would rename' if args.dry_run else 'renamed'} {old.name} -> {target.name}{note}")

        if not args.dry_run:
            os.rename(old, target)

        did += 1

    if not did:
        print("Nothing to migrate.")
    elif args.dry_run:
        print("Dry run: nothing changed. Run without --dry-run to rename.")
    else:
        print("Done. Run ./manage_models.py sync to check the renamed folders.")

    return 0


def cmd_path(cfg: Config, dest: Path, args) -> int:
    p = dest / folder_name(cfg.need(args.name))
    print(p)

    if not p.is_dir():
        print(f"warning: {p} doesn't exist yet (run sync)", file=sys.stderr)
        return 1

    return 0


# --------------------------------------------------------------------- main


def main(argv: list) -> int:
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(USAGE, end="")
        return 0

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dest", type=Path, default=None)
    common.add_argument("--config", type=Path, default=None)

    ap = argparse.ArgumentParser(prog="manage_models.py", usage="%(prog)s COMMAND ... (run with no arguments for help)")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("list", parents=[common])

    p = sub.add_parser("sync", parents=[common])
    p.add_argument("names", nargs="*", metavar="NAME")
    p.add_argument("--verify", action="store_true")

    p = sub.add_parser("add", parents=[common])
    p.add_argument("repo")
    p.add_argument("--name")
    p.add_argument("--include", action="append", nargs="+", metavar="PATTERN")
    p.add_argument("--revision")
    p.add_argument("--note")
    p.add_argument("--sync", action="store_true")

    p = sub.add_parser("remove", parents=[common])
    p.add_argument("name")
    p.add_argument("--delete", action="store_true")

    p = sub.add_parser("update", parents=[common])
    p.add_argument("names", nargs="*", metavar="NAME")
    p.add_argument("--check", action="store_true")

    p = sub.add_parser("migrate", parents=[common])
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("path", parents=[common])
    p.add_argument("name")

    args = ap.parse_args(argv)
    if not args.cmd:
        print(USAGE, end="")
        return 2

    dest = (args.dest or Path(os.environ.get("MODELS_DEST", SCRIPT_DIR))).resolve()
    if not dest.is_dir():
        raise Fail(f"{dest} doesn't exist. Is the drive mounted?")

    cfg = Config(args.config or dest / "models.json")

    handlers = {
        "list": cmd_list,
        "sync": cmd_sync,
        "add": cmd_add,
        "remove": cmd_remove,
        "update": cmd_update,
        "migrate": cmd_migrate,
        "path": cmd_path,
    }
    return handlers[args.cmd](cfg, dest, args)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Fail as e:
        print(C.red("error: ") + str(e), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to pick up where it stopped.", file=sys.stderr)
        sys.exit(130)
