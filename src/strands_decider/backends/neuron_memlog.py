"""Host-memory probes for a Neuron rank (STRANDS_NEURON_MEMLOG=<dir>): each rank appends one JSON
line per event to <dir>/rank<r>.jsonl -- the load's stages and every graph's first call -- with
its resident memory split as /proc/self/smaps_rollup splits it (anonymous vs file-backed)."""

from __future__ import annotations

import json
import os
import time
from typing import Any

_KEYS = ("Rss", "Pss", "Anonymous", "Private_Clean", "Private_Dirty", "Shared_Clean", "Swap")


def rollup() -> dict[str, float]:
    """The process's smaps_rollup fields, in MB."""
    out: dict[str, float] = {}
    try:
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in _KEYS:
                    out[k] = int(rest.split()[0]) / 1024
    except OSError:
        pass
    out["File"] = out.get("Rss", 0.0) - out.get("Anonymous", 0.0)
    return out


def mappings(top: int = 25) -> list[dict[str, Any]]:
    """The largest mappings by Rss (MB): their path (or [anon] / [heap]) and anonymous share,
    plus per-path totals, from /proc/self/smaps."""
    maps: dict[str, list[float]] = {}
    cur = None
    n_anon_small = 0
    try:
        with open("/proc/self/smaps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5 and "-" in parts[0] and ":" not in parts[0]:
                    cur = parts[5] if len(parts) >= 6 else "[anon]"
                    maps.setdefault(cur, [0.0, 0.0, 0])
                    maps[cur][2] += 1
                elif cur is not None and parts and parts[0] == "Rss:":
                    maps[cur][0] += int(parts[1]) / 1024
                elif cur is not None and parts and parts[0] == "Anonymous:":
                    maps[cur][1] += int(parts[1]) / 1024
    except OSError:
        return []
    del n_anon_small
    rows = [{"path": k, "rss_mb": v[0], "anon_mb": v[1], "n": v[2]} for k, v in maps.items()]
    rows.sort(key=lambda r: -r["rss_mb"])
    return rows[:top]


def mallinfo() -> dict[str, float]:
    """glibc's heap counters (MB): arena (sbrk), hblkhd (mmapped chunks), uordblks (in use),
    fordblks (free in the arenas)."""
    try:
        import ctypes

        class MI2(ctypes.Structure):
            _fields_ = [
                (n, ctypes.c_size_t)
                for n in (
                    "arena",
                    "ordblks",
                    "smblks",
                    "hblks",
                    "hblkhd",
                    "usmblks",
                    "fsmblks",
                    "uordblks",
                    "fordblks",
                    "keepcost",
                )
            ]

        libc = ctypes.CDLL("libc.so.6")
        libc.mallinfo2.restype = MI2
        m = libc.mallinfo2()
        return {
            k: getattr(m, k) / 2**20 for k in ("arena", "hblkhd", "uordblks", "fordblks", "hblks")
        }
    except Exception:
        return {}


class MemLog:
    def __init__(self, rank: int):
        self.dir = os.environ.get("STRANDS_NEURON_MEMLOG", "")
        self.on = bool(self.dir) and (
            rank == 0 or os.environ.get("STRANDS_NEURON_MEMLOG_ALL") == "1"
        )
        self.rank = rank
        self.t0 = time.time()
        self.last = rollup() if self.on else {}
        if self.on:
            os.makedirs(self.dir, exist_ok=True)
            self.path = os.path.join(self.dir, f"rank{rank}_{os.getpid()}.jsonl")

    def event(self, what: str, **extra: Any) -> None:
        if not self.on:
            return
        now = rollup()
        rec = {
            "t": round(time.time() - self.t0, 2),
            "what": what,
            "rss_mb": round(now.get("Rss", 0), 1),
            "anon_mb": round(now.get("Anonymous", 0), 1),
            "file_mb": round(now.get("File", 0), 1),
            "d_rss_mb": round(now.get("Rss", 0) - self.last.get("Rss", 0), 1),
            "d_anon_mb": round(now.get("Anonymous", 0) - self.last.get("Anonymous", 0), 1),
            **extra,
        }
        self.last = now
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def census(self, what: str, deep: bool = False) -> None:
        """A full breakdown: smaps_rollup, the largest mappings, glibc's heap, Python's objects by
        type (gc), and with deep the tracemalloc top (if tracing)."""
        if not self.on:
            return
        import gc
        import sys
        from collections import Counter

        gc.collect()
        types: Counter[str] = Counter()
        sizes: Counter[str] = Counter()
        for o in gc.get_objects():
            n = type(o).__name__
            types[n] += 1
            try:
                sizes[n] += sys.getsizeof(o)
            except Exception:
                pass
        rec: dict[str, Any] = {
            "what": what,
            "t": round(time.time() - self.t0, 2),
            "rollup": rollup(),
            "maps": mappings(),
            "malloc": mallinfo(),
            "gc_objects": sum(types.values()),
            "gc_top_count": types.most_common(25),
            "gc_top_bytes_mb": [(k, round(v / 2**20, 2)) for k, v in sizes.most_common(25)],
        }
        try:
            import torch

            # Tensors the process still references on the host (weights left on the CPU).
            host = 0
            nt = 0
            for o in gc.get_objects():
                if isinstance(o, torch.Tensor) and o.device.type == "cpu":
                    try:
                        host += o.untyped_storage().nbytes()
                        nt += 1
                    except Exception:
                        pass
            rec["cpu_tensors"] = nt
            rec["cpu_tensor_mb"] = round(host / 2**20, 1)
        except Exception as e:
            rec["cpu_tensor_error"] = repr(e)
        try:
            import tracemalloc

            if tracemalloc.is_tracing():
                cur, peak = tracemalloc.get_traced_memory()
                rec["tracemalloc_mb"] = (round(cur / 2**20, 1), round(peak / 2**20, 1))
                if deep:
                    snap = tracemalloc.take_snapshot()
                    rec["tracemalloc_top"] = [
                        (str(s.traceback[0]), round(s.size / 2**20, 2))
                        for s in snap.statistics("filename")[:25]
                    ]
        except Exception as e:
            rec["tracemalloc_error"] = repr(e)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _jemalloc_dump(tag: str) -> str:
    """jemalloc's heap profile (when preloaded with prof:true): mallctl("prof.dump")."""
    import ctypes

    try:
        lib = ctypes.CDLL(None)
        fn = lib.mallctl
    except (OSError, AttributeError):
        return "no jemalloc"
    path = os.path.join(os.environ.get("STRANDS_NEURON_MEMLOG", "/tmp"), f"jeprof_{os.getpid()}_{tag}.heap")
    p = ctypes.c_char_p(path.encode())
    rc = fn(b"prof.dump", None, None, ctypes.byref(p), ctypes.sizeof(p))
    return f"rc={rc} {path}"


def attribute(log: MemLog) -> None:
    """Steps that each release one candidate, with the resident memory after each (SIGUSR2):
    glibc's free memory (malloc_trim); each lowering's live StableHLO module, FX graph and HLO
    bytes (the backend's closures keep them); the compilation cache's in-memory NEFFs."""
    if not log.on:
        return
    import ctypes
    import gc

    import torch_neuronx

    c = torch_neuronx._C  # noqa: SLF001
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = libc.malloc_trim
    except (OSError, AttributeError):
        trim = None

    def settle(what: str, **kw: Any) -> None:
        gc.collect()
        if trim is not None:
            trim(0)
        log.event(what, malloc=mallinfo(), **kw)

    log.event("attr:jemalloc_before", dump=_jemalloc_dump("before"))
    try:
        st = dict(c._get_compilation_cache_stats())  # noqa: SLF001
        ent = list(c._get_compilation_cache_entries())  # noqa: SLF001
        log.event(
            "attr:stats",
            cc_entries=st.get("total_entries"),
            cc_mb=round(st.get("memory_usage_bytes", 0) / 2**20, 1),
            cc_neff_mb=round(sum(e["neff_size_bytes"] for e in ent) / 2**20, 1),
        )
    except Exception as e:
        log.event("attr:stats_error", error=repr(e))
    settle("attr:malloc_trim")
    from torch_neuronx.neuron_dynamo_backend import backend as nb

    lows = [o for o in gc.get_objects() if isinstance(o, nb._Lowering)]  # noqa: SLF001
    try:
        from torch_neuronx.neuron_dynamo_backend.cache_artifact import NeuronOutputCode

        codes = [o for o in gc.get_objects() if isinstance(o, NeuronOutputCode)]
    except Exception:
        codes = []
    hlo = 0
    for o in codes:
        for k in ("hlo_bytes", "_hlo_bytes"):
            v = getattr(o, k, None)
            if isinstance(v, (bytes, bytearray)):
                hlo += len(v)
    import torch.fx

    gms = [o for o in gc.get_objects() if isinstance(o, torch.fx.GraphModule)]
    log.event(
        "attr:objects",
        lowerings=len(lows),
        output_codes=len(codes),
        hlo_bytes_mb=round(hlo / 2**20, 1),
        graph_modules=len(gms),
        fx_nodes=sum(len(g.graph.nodes) for g in gms),
        code_attrs=sorted(vars(codes[0]).keys()) if codes else [],
    )
    for o in lows:
        o.stablehlo_mlir = None
    settle("attr:drop_stablehlo_mlir")
    for o in codes:
        for k in ("hlo_bytes", "_hlo_bytes"):
            if isinstance(getattr(o, k, None), (bytes, bytearray)):
                setattr(o, k, b"")
    settle("attr:drop_hlo_bytes")
    for o in lows:
        o.gm = None
    del gms
    settle("attr:drop_lowering_gm")
    try:
        c._clear_compilation_memory_cache()  # noqa: SLF001
        settle("attr:clear_compilation_memory_cache")
    except Exception as e:
        log.event("attr:clear_error", error=repr(e))
    import torch

    torch._dynamo.reset()  # noqa: SLF001
    settle("attr:dynamo_reset")
    log.event("attr:jemalloc_after", dump=_jemalloc_dump("after"))
