"""Fetch the weights that cannot be had with a plain ``from_pretrained``.

Three of the encoders in the study ship only inside very large multimodal
checkpoints: MiMo-V2.5 (316 GB), Inkling 2 Small (393 GB) and Hy4 (1.5 TB). A
safetensors file starts with a JSON header that gives the byte range of every
tensor, so the vision tower can be read with HTTP range requests and nothing
else has to be downloaded:

    MiMo-V2.5 vision transformer        364 tensors   1.46 GB   one shard
    Inkling 2 Small vision transformer  422 tensors   0.66 GB   one shard
    Hy4 vision transformer              649 tensors   2.46 GB   four shards

Four more are plain checkpoint files: V-JEPA 2 from Meta's original checkpoint
in its Hub repository, V-JEPA 2.1 from Meta's file server, Franca from a GitHub
release and DUNE from NAVER's file server.

Usage:
    python -m vfm.fetch_weights mimo
    python -m vfm.fetch_weights inkling2
    python -m vfm.fetch_weights hy4
    python -m vfm.fetch_weights vjepa21 vjepa2 franca dune

Only the standard library is used, so this runs before the environment exists.
"""

from __future__ import annotations

import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from vfm.common import WEIGHTS, hf_token

CHUNK = 1 << 22  # 4 MiB


def _request(url: str, start: int | None = None, end: int | None = None):
    """Open url, or bytes [start, end] of it.

    A server may ignore a Range header and answer with the whole file. Writing
    that into the middle of a checkpoint would corrupt it without any error, so
    an answer to a range request must be a 206 that starts at the byte asked for.
    """
    request = urllib.request.Request(url)
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end}")
    token = hf_token()
    if token and "huggingface.co" in url:
        request.add_header("Authorization", f"Bearer {token}")
    response = urllib.request.urlopen(request, timeout=120)
    if start is not None:
        content_range = response.headers.get("Content-Range") or ""
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range.strip())
        if response.status != 206 or not match or int(match[1]) != start or int(match[2]) > end:
            response.close()
            raise SystemExit(
                f"{url}: asked for bytes {start}-{end}, got HTTP {response.status} with "
                f"Content-Range {content_range!r}. The server does not serve byte ranges."
            )
    return response


def _read_range(url: str, start: int, end: int) -> bytes:
    with _request(url, start, end) as response:
        data = response.read(end - start + 1)
    if len(data) != end - start + 1:
        raise SystemExit(f"{url}: asked for bytes {start}-{end}, got {len(data)} bytes")
    return data


def remote_header(repo: str, filename: str, revision: str = "main"):
    """Return (url, offset of the data section, header dict) of a remote file."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    length = struct.unpack("<Q", _read_range(url, 0, 7))[0]
    header = json.loads(_read_range(url, 8, 8 + length - 1))
    return url, 8 + length, header


def _stream(url: str, start: int, end: int, handle, label: str) -> None:
    """Append bytes [start, end] of url to an open file, resuming on errors.

    Never writes more than was asked for, and returns only once all of it is
    written: a connection that ends early is resumed from where it stopped.
    """
    total = end - start + 1
    done = 0
    began = time.time()
    while done < total:
        try:
            with _request(url, start + done, end) as response:
                while done < total:
                    block = response.read(min(CHUNK, total - done))
                    if not block:
                        break
                    handle.write(block)
                    done += len(block)
                    if total > 50e6:
                        rate = done / max(time.time() - began, 1e-6) / 1e6
                        print(
                            f"\r  {label}: {done / 1e6:8.1f} / {total / 1e6:.1f} MB"
                            f"  ({rate:.1f} MB/s)",
                            end="",
                            flush=True,
                        )
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            code = getattr(error, "code", None)
            if code is not None and 400 <= code < 500 and code not in (408, 429):
                raise SystemExit(f"{label}: {url} answered HTTP {code} at byte {start + done}") from error
            print(f"\n  {label}: {error}; resuming at byte {done}", flush=True)
            time.sleep(5)
    if total > 50e6:
        print()


def _write_safetensors(path: Path, tensors: dict, payload_parts) -> None:
    """Write a safetensors file from a header and an iterable of byte writers."""
    header = json.dumps(tensors, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        for write in payload_parts:
            write(handle)
    tmp.replace(path)


def _fetch_block(out: Path, repo: str, shard: str, prefix: str, label: str, revision: str = "main") -> Path:
    """The tensors under `prefix` in one shard, which must lie in one contiguous
    byte range: one request, written out with their dtypes unchanged."""
    if out.exists():
        print(f"{out} already exists")
        return out
    url, data_start, header = remote_header(repo, shard, revision)
    wanted = {k: v for k, v in header.items() if k.startswith(prefix)}
    first = min(v["data_offsets"][0] for v in wanted.values())
    last = max(v["data_offsets"][1] for v in wanted.values())
    size = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in wanted.values())
    if size != last - first:
        raise SystemExit("the vision tensors are not contiguous in this shard")
    tensors = {
        name: {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [
                meta["data_offsets"][0] - first,
                meta["data_offsets"][1] - first,
            ],
        }
        for name, meta in wanted.items()
    }
    tensors["__metadata__"] = {"source": f"{repo}@{revision}/{shard}", "format": "pt"}
    print(f"{label}: {len(wanted)} tensors, {size / 1e9:.2f} GB")
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_safetensors(
        out,
        tensors,
        [lambda h: _stream(url, data_start + first, data_start + last - 1, h, label)],
    )
    return out


def fetch_mimo() -> Path:
    """The `visual.*` tensors of XiaomiMiMo/MiMo-V2.5, kept in bfloat16."""
    return _fetch_block(
        WEIGHTS / "mimo-v2.5-vision.safetensors",
        "XiaomiMiMo/MiMo-V2.5",
        "model_pp0_ep0_shard1.safetensors",
        "visual.",
        "MiMo-V2.5 vision tower",
    )


# The commit of thinkingmachines/Inkling-2-Small the post's weights come from.
INKLING2_REVISION = "8361e7a31ae7e9966a49a91d3994fde618936c2b"


def fetch_inkling2() -> Path:
    """The `model.visual.*` tensors of thinkingmachines/Inkling-2-Small.

    Most of the checkpoint is quantised to NVFP4. The vision transformer and
    its projector are stored in bfloat16 and are kept that way."""
    return _fetch_block(
        WEIGHTS / "inkling2-small-vision.safetensors",
        "thinkingmachines/Inkling-2-Small",
        "model-00024-of-00024.safetensors",
        "model.visual.",
        "Inkling 2 Small vision tower",
        revision=INKLING2_REVISION,
    )


def _fetch_prefix(out: Path, repo: str, revision: str, prefix: str, label: str) -> Path:
    """The tensors under `prefix`, wherever the repository's index puts them.

    A large checkpoint spreads a vision tower over several shards, between
    tensors of the language model. Each contiguous run of wanted tensors is one
    request; the runs are written one after another, dtypes unchanged."""
    if out.exists():
        print(f"{out} already exists")
        return out
    index_url = f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors.index.json"
    with _request(index_url) as response:
        index = json.loads(response.read())["weight_map"]
    shards = sorted({shard for name, shard in index.items() if name.startswith(prefix)})
    if not shards:
        raise SystemExit(f"{label}: no tensors under {prefix!r} in {repo}")
    tensors, writers, position = {}, [], 0
    for shard in shards:
        url, data_start, header = remote_header(repo, shard, revision)
        wanted = sorted(
            ((k, v) for k, v in header.items() if k.startswith(prefix)), key=lambda item: item[1]["data_offsets"][0]
        )
        runs: list[list] = []
        for name, meta in wanted:
            begin, end = meta["data_offsets"]
            if runs and runs[-1][1] == begin:
                runs[-1][1] = end
                runs[-1][2].append((name, meta))
            else:
                runs.append([begin, end, [(name, meta)]])
        for begin, end, members in runs:
            for name, meta in members:
                a, b = meta["data_offsets"]
                tensors[name] = {
                    "dtype": meta["dtype"],
                    "shape": meta["shape"],
                    "data_offsets": [position + a - begin, position + b - begin],
                }
            writers.append(
                lambda h, u=url, s=data_start + begin, e=data_start + end - 1, n=shard: _stream(u, s, e, h, f"{label} {n}")
            )
            position += end - begin
        print(f"{label}: {shard}: {len(wanted)} tensors in {len(runs)} run(s)", flush=True)
    tensors["__metadata__"] = {"source": f"{repo}@{revision}", "prefix": prefix, "format": "pt"}
    print(f"{label}: {len(tensors) - 1} tensors, {position / 1e9:.2f} GB")
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_safetensors(out, tensors, writers)
    return out


# The commit of tencent/Hy4-base the post's weights come from.
HY4_REVISION = "590e462ff0c58c07ec2e2555b3829a24718b33e1"


def fetch_hy4() -> Path:
    """The `vit.*` tensors of tencent/Hy4-base: the vision transformer and its adapter, in bfloat16."""
    return _fetch_prefix(WEIGHTS / "hy4-vision.safetensors", "tencent/Hy4-base", HY4_REVISION, "vit.", "Hy4 vision tower")


def _download(url: str, name: str, label: str) -> Path:
    """A whole file from a plain URL into the weights folder, resumable."""
    out = WEIGHTS / name
    if out.exists():
        print(f"{out} already exists")
        return out
    with _request(url, 0, 0) as response:
        total = int(response.headers["Content-Range"].split("/")[1])
    print(f"{label}: {total / 1e9:.2f} GB")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with open(tmp, "wb") as handle:
        _stream(url, 0, total - 1, handle, label)
    tmp.replace(out)
    return out


def fetch_vjepa21() -> Path:
    """V-JEPA 2.1 ViT-L/16 (distilled from ViT-G), 384 px."""
    return _download(
        "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
        "vjepa2_1_vitl_dist_vitG_384.pt",
        "vjepa2.1",
    )


def fetch_vjepa2() -> Path:
    """V-JEPA 2 ViT-L/16, 256 px: Meta's original checkpoint, from its copy on the Hub."""
    return _download(
        "https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/resolve/main/original/model.pth",
        "vjepa2_vitl.pt",
        "vjepa2",
    )


def fetch_franca() -> Path:
    """Franca ViT-L/14 (LAION-600M, fine-tuned at 518 px) and its RASA head."""
    release = "https://github.com/valeoai/Franca/releases/download/v1.1.0"
    _download(f"{release}/franca_vitl14_Laion_518_rasa.pth", "franca_vitl14_Laion_518_rasa.pth", "franca rasa")
    return _download(f"{release}/franca_vitl14_Laion_518.pth", "franca_vitl14_Laion_518.pth", "franca")


def fetch_dune() -> Path:
    """DUNE ViT-B/14, 448 px, the model of the paper."""
    return _download(
        "https://download.europe.naverlabs.com/dune/dune_vitbase14_448_paper.pth",
        "dune_vitbase14_448_paper.pth",
        "dune",
    )


if __name__ == "__main__":
    jobs = {
        "mimo": fetch_mimo,
        "inkling2": fetch_inkling2,
        "hy4": fetch_hy4,
        "vjepa21": fetch_vjepa21,
        "vjepa2": fetch_vjepa2,
        "franca": fetch_franca,
        "dune": fetch_dune,
    }
    chosen = sys.argv[1:] or list(jobs)
    for job in chosen:
        if job not in jobs:
            raise SystemExit(f"unknown target {job!r}; choose from {', '.join(jobs)}")
        print(jobs[job]())
