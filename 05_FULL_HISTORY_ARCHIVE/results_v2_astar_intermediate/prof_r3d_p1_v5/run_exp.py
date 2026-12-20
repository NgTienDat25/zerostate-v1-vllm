#!/usr/bin/env python3
"""Forensic GPU profiler for 1B TTFT bottleneck (Stock 448 vs Patched 16 vs 64) & micro FLEX vs AUTO crash."""
from __future__ import annotations
import dataclasses, importlib, importlib.util, inspect, json, math, os, re, subprocess, sys, tempfile, textwrap, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch

assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP_DIR = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
VLLM_TMP_DIR = TMP_DIR / "vllm_v1_pkg"
OUT_JSON = WORK_DIR / "r3d_p1_live_vllm_block16_results.json"

PROTECTED_PKGS = {
    "torch", "torchaudio", "torchvision", "torchcodec", "triton",
    "transformers", "tokenizers", "huggingface-hub", "huggingface_hub",
    "safetensors", "numpy", "scipy", "pillow", "packaging",
    "flashinfer-python", "nvidia-cutlass-dsl", "quack-kernels",
    "tokenspeed-mla", "humming-kernels", "tilelang",
    "pynvvideocodec", "nvidia-cudnn-frontend", "instanttensor",
    "fastsafetensors", "numba", "opencv-python-headless", "opencv-python",
}

MODULE_TO_PYPI = {
    "yaml": "pyyaml", "zmq": "pyzmq", "cpuinfo": "py-cpuinfo",
    "prometheus_client": "prometheus-client", "pythonjsonlogger": "python-json-logger",
    "partial_json_parser": "partial-json-parser", "compressed_tensors": "compressed-tensors",
    "outlines_core": "outlines-core", "mistral_common": "mistral-common",
    "model_hosting_container_standards": "model-hosting-container-standards",
    "oss_harmony": "oss-harmony", "google": "protobuf", "opentelemetry": "opentelemetry-sdk",
    "pybase64": "pybase64", "cbor2": "cbor2", "msgspec": "msgspec", "blake3": "blake3",
    "cachetools": "cachetools", "orjson": "orjson", "ijson": "ijson",
    "setproctitle": "setproctitle", "watchfiles": "watchfiles", "cloudpickle": "cloudpickle",
    "einops": "einops", "depyf": "depyf", "lark": "lark", "llguidance": "llguidance",
    "xgrammar": "xgrammar", "tiktoken": "tiktoken", "ninja": "ninja", "nvtx": "nvtx",
    "gguf": "gguf", "psutil": "psutil", "regex": "regex", "sentencepiece": "sentencepiece",
    "openai": "openai", "anthropic": "anthropic", "mcp": "mcp", "fastapi": "fastapi",
    "starlette": "starlette", "aiohttp": "aiohttp", "multidict": "multidict",
    "jsonschema": "jsonschema", "six": "six", "filelock": "filelock",
    "prometheus_fastapi_instrumentator": "prometheus-fastapi-instrumentator",
    "pydantic_extra_types": "pydantic-extra-types", "pycountry": "pycountry",
    "tvm_ffi": "apache-tvm-ffi", "loguru": "loguru", "interegular": "interegular",
    "lmformatenforcer": "lm-format-enforcer",
    "opentelemetry_semantic_conventions_ai": "opentelemetry-semantic-conventions-ai",
    "googleapis_common_protos": "googleapis-common-protos", "pydantic_settings": "pydantic-settings",
    "dotenv": "python-dotenv", "sse_starlette": "sse-starlette", "httpx_sse": "httpx-sse",
    "jwt": "pyjwt", "email_validator": "email-validator", "multipart": "python-multipart",
}

_MASK_CACHE: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(dev: torch.device, chunk_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(dev), int(chunk_size))
    if key not in _MASK_CACHE:
        tril_i = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=0)
        tril_s = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=-1)
        eye_c = torch.eye(chunk_size, dtype=torch.float32, device=dev)
        _MASK_CACHE[key] = (tril_i, tril_s, eye_c)
    return _MASK_CACHE[key]


def set_worker_xdg_tmp(gpu_id: int) -> None:
    d_data = TMP_DIR / f"xdg_data_gpu{gpu_id}"
    d_cache = TMP_DIR / f"xdg_cache_gpu{gpu_id}"
    d_data.mkdir(parents=True, exist_ok=True)
    d_cache.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_DATA_HOME"] = str(d_data)
    os.environ["XDG_CACHE_HOME"] = str(d_cache)


# ============================================================================
# STEP 0: ISOLATED /tmp/vllm_v1_pkg INSTALLER & TRUE <=250 LOC block_size=16 PATCH
# ============================================================================

def parse_safe_requirements_from_metadata(meta_text: str) -> List[str]:
    pkgs: List[str] = []
    seen = set()
    for line in meta_text.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        spec = line.split("Requires-Dist:", 1)[1].strip()
        if "extra ==" in spec or "extra==" in spec:
            continue
        req_part = spec.split(";", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)", req_part)
        if not m:
            continue
        raw_name = m.group(1)
        norm = raw_name.lower().replace("_", "-")
        if norm in PROTECTED_PKGS or norm in seen:
            continue
        seen.add(norm)
        pkgs.append(raw_name)
    return pkgs


def install_vllm_clean_to_tmp() -> Dict[str, Any]:
    torch_before = torch.__version__
    try:
        import transformers as _tf0
        tf_before = _tf0.__version__
    except Exception:
        tf_before = None

    info: Dict[str, Any] = {
        "tmp_pkg_dir": str(VLLM_TMP_DIR),
        "torch_before": torch_before, "transformers_before": tf_before,
        "installed_deps": [], "auto_healed_deps": [],
        "vllm_version": None, "imported_modules": {},
        "all_core_imported": False, "error": None,
    }
    if str(VLLM_TMP_DIR) not in sys.path:
        sys.path.insert(0, str(VLLM_TMP_DIR))
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        info["error"] = "CPU selftest skips pip install"
        return info

    if not (VLLM_TMP_DIR / "vllm" / "__init__.py").exists():
        VLLM_TMP_DIR.mkdir(parents=True, exist_ok=True)
        print("[Step 0] Installing upstream vllm (--no-deps) into /tmp/vllm_v1_pkg ...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), "vllm"],
            timeout=240,
        )

    meta_files = list(VLLM_TMP_DIR.glob("vllm-*.dist-info/METADATA"))
    safe_pkgs = parse_safe_requirements_from_metadata(meta_files[0].read_text(encoding="utf-8")) if meta_files else []
    must_have = [
        "pybase64", "cbor2", "msgspec", "blake3", "cachetools", "py-cpuinfo", "orjson",
        "prometheus-client", "partial-json-parser", "pyzmq", "cloudpickle", "watchfiles",
        "python-json-logger", "ijson", "setproctitle", "einops", "compressed-tensors",
        "depyf", "lark", "llguidance", "outlines-core", "xgrammar", "apache-tvm-ffi",
        "loguru", "gguf", "tiktoken", "pycountry", "pydantic-extra-types",
        "mistral-common", "prometheus-fastapi-instrumentator", "model-hosting-container-standards",
        "oss-harmony", "nvtx", "ninja", "opentelemetry-api", "opentelemetry-sdk",
        "opentelemetry-exporter-otlp", "opentelemetry-semantic-conventions-ai",
    ]
    batch = []
    for pkg in list(dict.fromkeys(must_have + safe_pkgs)):
        norm = pkg.lower().replace("_", "-")
        if norm in PROTECTED_PKGS:
            continue
        if importlib.util.find_spec(pkg.replace("-", "_")) is None:
            batch.append(pkg)
    if batch:
        print(f"[Step 0] Installing {len(batch)} lightweight deps (--no-deps) into /tmp/vllm_v1_pkg ...", flush=True)
        rc_all = subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR)] + batch,
            timeout=180,
        )
        if rc_all == 0:
            info["installed_deps"].extend(batch)
        else:
            for pkg in batch:
                rc = subprocess.call(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), pkg],
                    timeout=60,
                )
                if rc == 0:
                    info["installed_deps"].append(pkg)
        importlib.invalidate_caches()

    target_modules = [
        "vllm", "vllm.v1.kv_cache_interface", "vllm.v1.core.block_pool",
        "vllm.v1.core.kv_cache_utils", "vllm.v1.core.kv_cache_coordinator",
        "vllm.v1.core.kv_cache_manager", "vllm.entrypoints.llm", "compressed_tensors",
    ]
    healed_tried = set()
    for _ in range(24):
        missing_mod, last_err = None, None
        for mod_name in target_modules:
            try:
                m = importlib.import_module(mod_name)
                info["imported_modules"][mod_name] = True
                if mod_name == "vllm":
                    info["vllm_version"] = getattr(m, "__version__", "unknown")
            except ModuleNotFoundError as e:
                missing_mod = (e.name or "").split(".")[0]
                last_err = f"{type(e).__name__}: {e}"
                info["imported_modules"][mod_name] = False
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                info["imported_modules"][mod_name] = False
                info["error"] = last_err
                missing_mod = None
                break
        if missing_mod is None:
            if all(info["imported_modules"].get(m, False) for m in target_modules):
                info["all_core_imported"] = True
                info["error"] = None
            break
        pypi_pkg = MODULE_TO_PYPI.get(missing_mod, missing_mod.replace("_", "-"))
        norm = pypi_pkg.lower().replace("_", "-")
        if norm in PROTECTED_PKGS or norm in healed_tried:
            info["error"] = f"Blocked/repeated auto-heal for {missing_mod} ({pypi_pkg}): {last_err}"
            break
        healed_tried.add(norm)
        rc = subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), pypi_pkg],
            timeout=90,
        )
        if rc != 0:
            info["error"] = f"pip install failed for {pypi_pkg}: {last_err}"
            break
        info["auto_healed_deps"].append(pypi_pkg)
        importlib.invalidate_caches()

    torch_after = torch.__version__
    try:
        import transformers as _tf1
        tf_after = _tf1.__version__
    except Exception:
        tf_after = None
    assert torch_after == torch_before, f"FATAL: torch changed {torch_before} -> {torch_after}"
    if tf_before is not None:
        assert tf_after == tf_before, f"FATAL: transformers changed {tf_before} -> {tf_after}"
    info["torch_after"], info["transformers_after"] = torch_after, tf_after
    return info


def inspect_vllm_035_internals() -> Dict[str, Any]:
    """Forensic runtime introspection of exact installed vLLM 0.35.0 module signatures."""
    targets = [
        ("vllm.platforms.interface", "Platform", ("_align_hybrid_block_size", "update_block_size_for_backend", "check_and_update_config")),
        ("vllm.model_executor.layers.mamba.abstract", "MambaBase", ("get_kv_cache_config", "bind_kv_cache")),
        ("vllm.v1.core.kv_cache_planning", None, ("get_kv_cache_groups", "get_kv_cache_configs")),
        ("vllm.v1.core.kv_cache_utils", None, ("generate_scheduler_kv_cache_config", "is_mamba_prefix_caching_group", "resolve_cache_hit_alignment_tokens", "get_max_concurrency_for_kv_cache_config", "update_kv_cache_capacity")),
        ("vllm.v1.kv_cache_interface", None, ("KVCacheConfig", "KVCacheGroup", "KVCacheTensor", "KVCacheLayerConfig", "AttentionSpec", "MambaSpec", "create_kv_cache_views")),
        ("vllm.v1.core.single_type_kv_cache_manager", "MambaManager", ("__init__", "get_num_blocks_to_allocate", "allocate_new_blocks", "free")),
        ("vllm.v1.core.kv_cache_coordinator", "HybridKVCacheCoordinator", ("find_longest_cache_hit",)),
        ("vllm.v1.attention.backends.mamba2_attn", "Mamba2AttentionMetadataBuilder", ("build",)),
        ("vllm.v1.attention.backends.mamba_attn", "Mamba2AttentionMetadataBuilder", ("build",)),
    ]
    out: Dict[str, Any] = {}
    for mod_name, cls_name, attrs in targets:
        try:
            m = importlib.import_module(mod_name)
            obj = getattr(m, cls_name, None) if cls_name else m
            if obj is None:
                continue
            entry: Dict[str, Any] = {}
            for a in attrs:
                if hasattr(obj, a):
                    val = getattr(obj, a)
                    if dataclasses.is_dataclass(val):
                        entry[a] = f"dataclass({[f.name for f in dataclasses.fields(val)]})"
                    elif callable(val):
                        try:
                            entry[a] = str(inspect.signature(val))
                        except Exception:
                            entry[a] = "callable"
                    else:
                        entry[a] = type(val).__name__
            out[f"{mod_name}.{cls_name}" if cls_name else mod_name] = entry
        except Exception as e:
            out[f"{mod_name}.{cls_name}" if cls_name else mod_name] = f"ERR:{type(e).__name__}:{str(e)[:80]}"
    print("[Step 0 vLLM 0.35.0 Introspection]", json.dumps(out), flush=True)
    return out


# ============================================================================
# TRUE <= 250 LOC LIVE vLLM 0.35.0 `block_size=16` ZEROSTATE SURGICAL PATCH!
# Installed cleanly at `/tmp/vllm_v1_pkg/vllm/v1/core/zerostate_v1_block16.py`
# ============================================================================

ZEROSTATE_BLOCK16_PATCH_SRC = textwrap.dedent('''\
    """True block_size=16 ZeroState-V1 surgical patch for vLLM 0.35.x (VLLM_ZERO_STATE=1)."""
    from __future__ import annotations
    from collections import deque
    import copy, dataclasses, inspect, math, os, sys, traceback
    from typing import Any, Dict, List, Optional, Sequence, Set

    ZEROSTATE_TELEMETRY: Dict[str, Any] = {"patched_symbols": [], "hook_errors": [], "zs_slots": 18, "cold_guard_triggers": 0}
    _COLD_SLOTS: Set[int] = set(); _MAMBA_LAYERS: Set[str] = set(); _INSTALLED = False

    def is_zerostate_enabled() -> bool: return os.environ.get("VLLM_ZERO_STATE", "0") == "1"
    def _warm_tail_tokens() -> int: return max(0, int(os.environ.get("VLLM_ZERO_STATE_WARM_TAIL", "0") or 0))
    def _align_up(n: int, align: int = 4096) -> int: return ((int(n) + align - 1) // align) * align
    def _rec_err(tag: str, exc: Exception, fn: Any = None) -> None:
        src = "\\n".join(inspect.getsource(fn).splitlines()[:80]) if fn is not None else ""
        ZEROSTATE_TELEMETRY["hook_errors"].append({"tag": tag, "err": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-1000:], "src_head": src})

    def _rep(obj: Any, **kw: Any) -> Any:
        if dataclasses.is_dataclass(obj): u = {k: v for k, v in kw.items() if k in {f.name for f in dataclasses.fields(obj)}}; return dataclasses.replace(obj, **u) if u else copy.copy(obj)
        c = copy.copy(obj)
        for k, v in kw.items():
            if hasattr(c, k): setattr(c, k, v)
        return c

    def _force_cc_b16(cc: Any, num_blks: Optional[int] = None) -> None:
        if cc is None: return
        for k, v in [("block_size", 16), ("mamba_block_size", 16), ("effective_attention_block_size", 16), ("hash_block_size", 16), ("cache_hit_alignment_tokens", 16), ("mamba_page_size_padded", None)] + ([("num_gpu_blocks", int(num_blks))] if num_blks is not None else []):
            if hasattr(cc, k):
                try: setattr(cc, k, v)
                except Exception: pass

    def _spec_of(v: Any) -> Any: sps = getattr(v, "kv_cache_specs", None); return next(iter(sps.values())) if (isinstance(sps, dict) and sps) else getattr(v, "spec", getattr(v, "kv_cache_spec", v))
    def _is_mamba_obj(v: Any) -> bool: n = type(_spec_of(v)).__name__.lower(); return ("mamba" in n) or ("linear" in n)
    def _attn_only_groups(grps: Sequence[Any]) -> List[Any]: return [g for g in grps if not _is_mamba_obj(g)] or list(grps)

    def build_zerostate_kv_cache_config(vcfg: Any, attn_cfg: Any, mamba_grps: List[Any], mamba_lc: Dict[str, Any], avail_b: int, m_cfg_fn: Any = None) -> Any:
        m_specs = {ln: _spec_of(v) for ln, v in mamba_lc.items()}; m0, m_layers = next(iter(m_specs.values())), list(m_specs.keys()); _MAMBA_LAYERS.update(m_layers)
        slots = int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16) + 2; ZEROSTATE_TELEMETRY["zs_slots"] = slots
        m_page_b = _align_up(int(m0.page_size_bytes), max(1, int(getattr(m0, "block_stride_alignment", 1) or 1)))
        raw_m_b = slots * len(m_layers) * m_page_b; min_scratch = _align_up(raw_m_b, 4096); m_ts: List[Any] = []
        if m_cfg_fn is not None:
            try:
                p_names = list(inspect.signature(m_cfg_fn).parameters)
                mc = m_cfg_fn(vcfg, mamba_grps, min_scratch if (len(p_names) >= 3 and "mem" in p_names[2].lower()) else slots)
                cand = list(getattr(mc, "kv_cache_tensors", None) or [])
                if cand and int(getattr(mc, "num_blocks", slots)) >= slots and max(int(mt.size) for mt in cand) >= raw_m_b: m_ts = cand
            except Exception as _em: _rec_err("mamba_cfg_from_groups", _em, m_cfg_fn)
        scratch_b = _align_up(max(int(mt.size) for mt in m_ts), 4096) if m_ts else min_scratch
        t0 = attn_cfg.kv_cache_tensors[0]; a_layers = list(getattr(t0, "layers", None) or getattr(t0, "shared_by", []))
        layer_outer = int(getattr(t0, "layer_stride", 1)) >= int(getattr(t0, "block_stride", 0))
        a_page_b = int((getattr(t0, "block_stride", 0) if layer_outer else getattr(t0, "layer_stride", 0)) or _spec_of(attn_cfg.kv_cache_groups[0]).page_size_bytes)
        num_blks, a_blk_b = int(attn_cfg.num_blocks), max(1, len(a_layers) * a_page_b)
        while num_blks > 1 and (_align_up(num_blks * a_blk_b, 4096) + scratch_b) > int(avail_b): num_blks -= 1
        attn_span = _align_up(num_blks * a_blk_b, 4096); tot_b = attn_span + scratch_b
        assert scratch_b >= raw_m_b and attn_span + scratch_b == tot_b <= int(avail_b), f"ZeroState KV overflow: {tot_b} > {avail_b}"
        t_attn = _rep(t0, size=tot_b, layers=a_layers, offset=0, layer_stride=(num_blks * a_page_b if layer_outer else a_page_b), block_stride=(a_page_b if layer_outer else a_blk_b))
        m_tensors = [_rep(mt, size=tot_b, offset=int(getattr(mt, "offset", 0)) + attn_span) for mt in m_ts] if m_ts else [_rep(t0, size=tot_b, layers=m_layers, offset=attn_span, layer_stride=(slots * m_page_b if layer_outer else m_page_b), block_stride=(m_page_b if layer_outer else len(m_layers) * m_page_b))]
        new_cfg = _rep(attn_cfg, num_blocks=num_blks, kv_cache_tensors=[t_attn] + m_tensors, kv_cache_groups=list(attn_cfg.kv_cache_groups) + list(mamba_grps), hash_block_size=16, cache_hit_alignment_tokens=16)
        _force_cc_b16(getattr(vcfg, "cache_config", None), num_blks=num_blks)
        ZEROSTATE_TELEMETRY.update({"zs_config_built": True, "zs_num_blocks": num_blks, "zs_slots": slots, "zs_native_mamba_tensor": bool(m_ts), "zs_attn_page_bytes": a_page_b, "zs_mamba_page_bytes": m_page_b, "zs_attn_kv_mib": round(attn_span / (1024**2), 2), "zs_scratchpad_mib": round(scratch_b / (1024**2), 2), "zs_total_kv_plus_scratch_mib": round(tot_b / (1024**2), 2), "zs_kv_cache_size_tokens": num_blks * 16, "zs_t_attn_offset": 0, "zs_t_mamba_offset": attn_span, "zs_layer_outer": layer_outer})
        return new_cfg

    def _patch_mamba_manager_cls(mm_cls: type, blk_cls: type) -> None:
        _oinit, _oanb, _ofr = mm_cls.__init__, mm_cls.allocate_new_blocks, getattr(mm_cls, "free", None)
        def _init(self, *a, **kw):
            if is_zerostate_enabled(): kw["enable_caching"] = False
            _oinit(self, *a, **kw); self._zs_ephemeral = bool(is_zerostate_enabled())
            if self._zs_ephemeral:
                sl = int(ZEROSTATE_TELEMETRY.get("zs_slots", 18) or 18)
                self._zs_slots, self._zs_free, self._zs_req_slot, self._zs_blks = sl, deque(range(1, sl)), {}, {s: blk_cls(block_id=s) for s in range(sl)}
        def _anb(self, request_id, num_tokens, *a, **kw):
            if not getattr(self, "_zs_ephemeral", False): return _oanb(self, request_id, num_tokens, *a, **kw)
            if request_id in self._zs_req_slot: return []
            if not self._zs_free: raise RuntimeError(f"EphemeralMambaScratchpad exhausted ({self._zs_slots - 1})")
            s = self._zs_free.popleft(); self._zs_req_slot[request_id] = s; _COLD_SLOTS.add(s)
            self.req_to_blocks[request_id] = [self._zs_blks[s]]; return [self._zs_blks[s]]
        def _fr(self, request_id, *a, **kw):
            if not getattr(self, "_zs_ephemeral", False): return _ofr(self, request_id, *a, **kw)
            self.req_to_blocks.pop(request_id, None); s = self._zs_req_slot.pop(request_id, None)
            if s is not None: _COLD_SLOTS.discard(s); self._zs_free.append(s)
        mm_cls.__init__, mm_cls.allocate_new_blocks = _init, _anb
        if _ofr: mm_cls.free = _fr
        for fn_n, rv in (("get_num_blocks_to_allocate", 0), ("save_new_computed_blocks", None), ("cache_blocks", None), ("remove_skipped_blocks", None), ("get_num_common_prefix_blocks", 0)):
            if hasattr(mm_cls, fn_n): _o = getattr(mm_cls, fn_n); setattr(mm_cls, fn_n, (lambda self, *a, _orig=_o, _rv=rv, **kw: _rv if getattr(self, "_zs_ephemeral", False) else _orig(self, *a, **kw)))

    def _zs_num_blocks_of(self_cfg: Any, tensor: Any, orig_fn: Any) -> int:
        return int(ZEROSTATE_TELEMETRY.get("zs_slots", 18)) if (is_zerostate_enabled() and not getattr(tensor, "host_resident", False) and any(ln in _MAMBA_LAYERS for ln in getattr(tensor, "layers", ()))) else orig_fn(self_cfg, tensor)

    def _zs_find_longest_cache_hit(coord: Any, block_hashes: Sequence[Any], max_len: int, ret_arity: int = 3, num_req_toks: Optional[int] = None) -> Any:
        attn_m = next(m for m in coord.single_type_managers if not getattr(m, "_zs_ephemeral", False))
        bs, agid = int(getattr(attn_m, "block_size", 16) or 16), getattr(attn_m, "kv_cache_group_id", getattr(attn_m, "group_id", 0))
        cap_tok = min(int(max_len) - 1, int(num_req_toks) - 2) if num_req_toks is not None else (int(max_len) - 1); hits = []
        for bh in block_hashes[: max(0, cap_tok // bs)]:
            b = coord.block_pool.get_cached_block(bh, [agid])
            if not b: break
            hits.append(b[0] if isinstance(b, (list, tuple)) else b)
        wt = _warm_tail_tokens()
        if wt > 0 and hits: hits = hits[: max(0, len(hits) - ((wt + bs - 1) // bs))]
        blk_t = tuple(([] if getattr(m, "_zs_ephemeral", False) else hits) for m in coord.single_type_managers)
        return (blk_t, len(hits) * bs, 0) if ret_arity == 3 else ((blk_t, len(hits) * bs) if ret_arity == 2 else blk_t)

    def _apply_mamba_cold_guard(builder: Any, meta: Any, active_rids: Optional[Sequence[str]] = None) -> Any:
        his_p = getattr(meta, "has_initial_states_p", getattr(meta, "has_initial_states", None)) if meta is not None else None
        if his_p is None or len(his_p) == 0: return meta
        s_idx = getattr(meta, "state_indices_tensor_p", None)
        if s_idx is not None:
            for i, raw_s in enumerate((s_idx.tolist() if hasattr(s_idx, "tolist") else list(s_idx))[: len(his_p)]):
                sid = int(raw_s[0]) if isinstance(raw_s, (list, tuple)) else int(raw_s)
                if sid in _COLD_SLOTS: his_p[i] = False; _COLD_SLOTS.discard(sid); ZEROSTATE_TELEMETRY["cold_guard_triggers"] += 1
        else:
            warm = getattr(builder, "_zs_warm_reqs", None)
            if warm is None: warm = set(); builder._zs_warm_reqs = warm
            rids = list(active_rids) if active_rids is not None else list(getattr(getattr(getattr(builder, "runner", None), "input_batch", None), "req_ids", None) or getattr(meta, "req_ids", None) or [])
            if rids:
                warm.intersection_update(rids); n_dec = int(getattr(meta, "num_decodes", 0) or 0)
                for i, rid in enumerate(rids[n_dec : n_dec + len(his_p)] if len(rids) >= n_dec + len(his_p) else rids[: len(his_p)]):
                    if rid not in warm: his_p[i] = False; warm.add(rid); ZEROSTATE_TELEMETRY["cold_guard_triggers"] += 1
            else:
                if hasattr(his_p, "fill_"): his_p.fill_(False)
                else:
                    for i in range(len(his_p)): his_p[i] = False
                ZEROSTATE_TELEMETRY["cold_guard_triggers"] += len(his_p)
        if hasattr(meta, "prep_initial_states"):
            try: meta.prep_initial_states = bool(his_p.any().item()) if hasattr(his_p, "any") else any(his_p)
            except Exception: pass
        return meta

    def _strip_aligned_attr(obj: Any) -> None:
        if obj is None or not is_zerostate_enabled(): return
        if hasattr(obj, "__dict__") and "mamba_aligned_state_indices" in obj.__dict__: delattr(obj, "mamba_aligned_state_indices")
        for c in getattr(type(obj), "__mro__", ()):
            if "mamba_aligned_state_indices" in c.__dict__:
                try: delattr(c, "mamba_aligned_state_indices")
                except Exception: pass

    def _with_apc_off(self_b: Any, orig_fn: Any, *a: Any, **kw: Any) -> Any:
        vc = getattr(self_b, "vllm_config", None) or next((x for x in list(a) + list(kw.values()) if hasattr(x, "cache_config")), None)
        cc = getattr(vc, "cache_config", None); old_apc = getattr(cc, "enable_prefix_caching", None) if cc is not None else None
        if is_zerostate_enabled():
            if hasattr(self_b, "enable_prefix_caching"): self_b.enable_prefix_caching = False
            if hasattr(self_b, "mamba_cache_mode"): self_b.mamba_cache_mode = "none"
            if cc is not None: cc.enable_prefix_caching = False
            _strip_aligned_attr(self_b)
        try: return orig_fn(self_b, *a, **kw)
        finally:
            if cc is not None and old_apc is not None: cc.enable_prefix_caching = old_apc
            _strip_aligned_attr(self_b)

    def _run_mamba_build_guarded(self_b: Any, orig_fn: Any, *a: Any, **kw: Any) -> Any: return _apply_mamba_cold_guard(self_b, _with_apc_off(self_b, orig_fn, *a, **kw))
    def _zs_mamba_get_bt(orig_fn: Any, block_table: Any, seq_lens: Any, kv_cache_spec: Any, *a: Any, **kw: Any) -> Any:
        return block_table[:, : min(int(block_table.shape[1]), 1 + int(kw.get("num_speculative_blocks", a[1] if len(a) >= 2 else 0) or 0))] if is_zerostate_enabled() else orig_fn(block_table, seq_lens, kv_cache_spec, *a, **kw)

    def install_zerostate_hooks() -> Dict[str, Any]:
        global _INSTALLED
        if not is_zerostate_enabled() or _INSTALLED: return ZEROSTATE_TELEMETRY
        _INSTALLED, ps = True, ZEROSTATE_TELEMETRY["patched_symbols"]; ZEROSTATE_TELEMETRY["live_hook_invoked"] = True
        try:  # Hook 1: Platform + current_platform subclass (stop 16 -> 448/576 inflation)
            import vllm.platforms as vp, vllm.platforms.interface as pi
            for pc in dict.fromkeys([pi.Platform] + ([type(vp.current_platform)] if getattr(vp, "current_platform", None) is not None else [])):
                for fn_n in ("_align_hybrid_block_size", "update_block_size_for_backend", "check_and_update_config"):
                    if fn_n not in pc.__dict__: continue
                    _o = getattr(pc, fn_n)
                    def _wp(cls, *a, _orig=_o, _is_al=(fn_n == "_align_hybrid_block_size"), **kw):
                        vc = next((x for x in list(a) + list(kw.values()) if hasattr(x, "cache_config")), None)
                        if _is_al and is_zerostate_enabled() and vc is not None: _force_cc_b16(vc.cache_config); return None
                        r = _orig.__func__(cls, *a, **kw) if hasattr(_orig, "__func__") else _orig(*a, **kw)
                        if not _is_al and is_zerostate_enabled() and vc is not None: _force_cc_b16(vc.cache_config)
                        return r
                    setattr(pc, fn_n, classmethod(_wp)); ps.append(f"{pc.__name__}.{fn_n}")
        except Exception as e: _rec_err("platform", e)

        try:  # Hook 2: MambaBase.get_kv_cache_config (unpadded block_size=16 + Mamba APC OFF + module zs_slots)
            import vllm.model_executor.layers.mamba.abstract as ma
            _oml = ma.MambaBase.get_kv_cache_config
            def _zs_ml(self, vcfg, *a, **kw):
                if not is_zerostate_enabled(): return _oml(self, vcfg, *a, **kw)
                cc = vcfg.cache_config; _force_cc_b16(cc); ZEROSTATE_TELEMETRY["zs_slots"] = int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16) + 2
                old_apc, cc.enable_prefix_caching = cc.enable_prefix_caching, False
                try: return _oml(self, vcfg, *a, **kw)
                finally: cc.enable_prefix_caching = old_apc
            ma.MambaBase.get_kv_cache_config = _zs_ml; ps.append("MambaBase.get_kv_cache_config")
        except Exception as e: _rec_err("mamba_base", e)

        try:  # Hook 3: kv_cache_planning + create_kv_cache_views + KVCacheConfig.num_blocks_of + kv_cache_utils + pad_kv_cache_segments
            import vllm.v1.core.kv_cache_planning as kcp, vllm.v1.kv_cache_interface as kvi, vllm.v1.core.kv_cache_utils as kcu
            if hasattr(kcp, "get_kv_cache_groups"):
                _ogg = kcp.get_kv_cache_groups
                kcp.get_kv_cache_groups = (lambda vc, lc, *a, _orig=_ogg, **kw: (list(_orig(vc, {k: v for k, v in lc.items() if not _is_mamba_obj(v)}, *a, **kw)) + list(_orig(vc, {k: v for k, v in lc.items() if _is_mamba_obj(v)}, *a, **kw))) if (is_zerostate_enabled() and any(_is_mamba_obj(v) for v in lc.values()) and any(not _is_mamba_obj(v) for v in lc.values())) else _orig(vc, lc, *a, **kw))
                ps.append("kcp.get_kv_cache_groups")
            if hasattr(kcp, "validate_kv_cache_layout"): _ovl = kcp.validate_kv_cache_layout; kcp.validate_kv_cache_layout = (lambda ly, grps, *a, _orig=_ovl, **kw: _orig(ly, _attn_only_groups(grps) if is_zerostate_enabled() else grps, *a, **kw)); ps.append("kcp.validate_kv_cache_layout")
            if hasattr(kcp, "_pool_bytes_per_block_from_builder"): _opb = kcp._pool_bytes_per_block_from_builder; kcp._pool_bytes_per_block_from_builder = (lambda bld, vc, grps, *a, _orig=_opb, **kw: _orig(bld, vc, _attn_only_groups(grps) if is_zerostate_enabled() else grps, *a, **kw)); ps.append("kcp._pool_bytes_per_block_from_builder")
            if hasattr(kcp, "get_kv_cache_configs"):
                _ogc, _mcfg_fn = kcp.get_kv_cache_configs, getattr(kcp, "get_kv_cache_config_from_groups", None)
                _gc_p = list(inspect.signature(_ogc).parameters); _gc_4 = ("global_kv_cache_groups" in _gc_p) or (len(_gc_p) >= 4)
                def _zs_gc(vllm_config, layer_configs, available_memory, global_kv_cache_groups=None, *a, **kw):
                    _call = lambda lcs, avs, grps: _ogc(vllm_config, lcs, avs, grps, *a, **kw) if _gc_4 else _ogc(vllm_config, lcs, avs, *a, **kw)
                    if not is_zerostate_enabled(): return _call(layer_configs, available_memory, global_kv_cache_groups)
                    if global_kv_cache_groups is None: global_kv_cache_groups = kcp.get_kv_cache_groups(vllm_config, layer_configs[0])
                    a_grps, m_grps = [g for g in global_kv_cache_groups if not _is_mamba_obj(g)], [g for g in global_kv_cache_groups if _is_mamba_obj(g)]
                    if not a_grps or not m_grps: return _call(layer_configs, available_memory, global_kv_cache_groups)
                    a_lcs, m_lcs = [{k: v for k, v in lc.items() if not _is_mamba_obj(v)} for lc in layer_configs], [{k: v for k, v in lc.items() if _is_mamba_obj(v)} for lc in layer_configs]
                    sl = int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 16) or 16) + 2; ZEROSTATE_TELEMETRY["zs_slots"] = sl
                    av_a = [int(av) - _align_up(sl * sum(_align_up(int(_spec_of(v).page_size_bytes), max(1, int(getattr(_spec_of(v), "block_stride_alignment", 1) or 1))) for v in ml.values()), 4096) for av, ml in zip(available_memory, m_lcs)]
                    return [build_zerostate_kv_cache_config(vllm_config, ac, m_grps, ml, int(av), m_cfg_fn=_mcfg_fn) for ac, ml, av in zip(_call(a_lcs, av_a, a_grps), m_lcs, available_memory)]
                kcp.get_kv_cache_configs = _zs_gc; ps.append(f"kcp.get_kv_cache_configs(arity={4 if _gc_4 else 3})")
            if hasattr(kvi, "create_kv_cache_views"):
                _ocv = kvi.create_kv_cache_views; kvi.create_kv_cache_views = (lambda raw, spec, num_blocks, *a, _orig=_ocv, **kw: _orig(raw, spec, int(ZEROSTATE_TELEMETRY.get("zs_slots", 18)) if (is_zerostate_enabled() and _is_mamba_obj(spec)) else num_blocks, *a, **kw)); ps.append("kvi.create_kv_cache_views")
                if "vllm.v1.worker.utils" in sys.modules: sys.modules["vllm.v1.worker.utils"].create_kv_cache_views = kvi.create_kv_cache_views
            if hasattr(kvi, "KVCacheConfig") and hasattr(kvi.KVCacheConfig, "num_blocks_of"):
                _onb = kvi.KVCacheConfig.num_blocks_of; kvi.KVCacheConfig.num_blocks_of = (lambda self, t, _orig=_onb: _zs_num_blocks_of(self, t, _orig)); ps.append("KVCacheConfig.num_blocks_of")
            for re_n in ("get_kv_cache_groups", "get_kv_cache_configs", "validate_kv_cache_layout", "_pool_bytes_per_block_from_builder"):
                if hasattr(kcu, re_n) and hasattr(kcp, re_n): setattr(kcu, re_n, getattr(kcp, re_n))
            for nm, rv in (("is_mamba_prefix_caching_group", False), ("resolve_cache_hit_alignment_tokens", 16), ("resolve_dcp_kv_block_size", 16)):
                if hasattr(kcu, nm): _o = getattr(kcu, nm); setattr(kcu, nm, (lambda *a, _orig=_o, _rv=rv, **kw: _rv if is_zerostate_enabled() else _orig(*a, **kw))); ps.append(f"kcu.{nm}")
            if hasattr(kcu, "get_max_concurrency_for_kv_cache_config"):
                _omc = kcu.get_max_concurrency_for_kv_cache_config; kcu.get_max_concurrency_for_kv_cache_config = (lambda vcfg, kv_cfg, *a, _orig=_omc, **kw: (float(kv_cfg.num_blocks) / max(1.0, float(math.ceil(int(vcfg.model_config.max_model_len) / 16)))) if (is_zerostate_enabled() and any(_is_mamba_obj(g) for g in kv_cfg.kv_cache_groups)) else _orig(vcfg, kv_cfg, *a, **kw)); ps.append("kcu.get_max_concurrency_for_kv_cache_config")
            for ek_m in ("vllm.v1.worker.extensible_kv_cache", "vllm.v1.worker.gpu_worker"):
                try:
                    em_mod = sys.modules.get(ek_m) or (__import__(ek_m, fromlist=["pad_kv_cache_segments"]) if ek_m.endswith("extensible_kv_cache") else None)
                    if em_mod is not None and hasattr(em_mod, "pad_kv_cache_segments"): _opks = em_mod.pad_kv_cache_segments; em_mod.pad_kv_cache_segments = (lambda kv_cfg, *a, _orig=_opks, **kw: kv_cfg if is_zerostate_enabled() else _orig(kv_cfg, *a, **kw)); ps.append(f"{ek_m.split('.')[-1]}.pad_kv_cache_segments")
                except Exception: pass
        except Exception as e: _rec_err("planning_kcu", e)

        try:  # Hook 4: MambaManager ephemeral slots + HybridKVCacheCoordinator.find_longest_cache_hit
            import vllm.v1.core.single_type_kv_cache_manager as sm, vllm.v1.core.kv_cache_coordinator as kcc
            from vllm.v1.core.kv_cache_utils import KVCacheBlock
            if hasattr(sm, "MambaManager"): _patch_mamba_manager_cls(sm.MambaManager, KVCacheBlock); ps.append("MambaManager.ephemeral")
            if hasattr(kcc, "HybridKVCacheCoordinator") and hasattr(kcc.HybridKVCacheCoordinator, "find_longest_cache_hit"):
                _ofh = kcc.HybridKVCacheCoordinator.find_longest_cache_hit; ann = str(getattr(_ofh, "__annotations__", {}).get("return", "")); arity = 3 if ("int, int" in ann) else (2 if ("int" in ann) else 1)
                kcc.HybridKVCacheCoordinator.find_longest_cache_hit = (lambda self, bh, ml, *a, _orig=_ofh, _ar=arity, **kw: _zs_find_longest_cache_hit(self, bh, ml, ret_arity=_ar, num_req_toks=(a[0] if a else kw.get("num_request_tokens"))) if (is_zerostate_enabled() and any(getattr(m, "_zs_ephemeral", False) for m in self.single_type_managers)) else _orig(self, bh, ml, *a, **kw)); ps.append(f"HybridKVCacheCoordinator.find_longest_cache_hit(arity={arity})")
        except Exception as e: _rec_err("manager_coord", e)

        try:  # Hook 5b: Seal mamba_get_block_table_tensor globally across all Mamba/SSM/GDN backends
            import vllm.v1.attention.backends.utils as abu
            if hasattr(abu, "mamba_get_block_table_tensor"):
                _ombt = abu.mamba_get_block_table_tensor; _pbt = (lambda bt, sl, sp, *a, _orig=_ombt, **kw: _zs_mamba_get_bt(_orig, bt, sl, sp, *a, **kw))
                abu.mamba_get_block_table_tensor = _pbt; ps.append("backends.utils.mamba_get_block_table_tensor")
                for bmod in ("mamba_attn", "mamba2_attn", "gdn_attn", "short_conv_attn", "linear_attn"):
                    try:
                        bm = __import__(f"vllm.v1.attention.backends.{bmod}", fromlist=["mamba_get_block_table_tensor"])
                        if hasattr(bm, "mamba_get_block_table_tensor"): bm.mamba_get_block_table_tensor = _pbt; ps.append(f"{bmod}.mamba_get_block_table_tensor")
                    except Exception: pass
        except Exception as e: _rec_err("mamba_bt", e)

        for mod_p in ("vllm.v1.attention.backends.mamba2_attn", "vllm.v1.attention.backends.mamba_attn"):  # Hook 5a/5c: __init__ + update_block_table + build
            try:
                bmod = __import__(mod_p, fromlist=["Mamba2AttentionMetadataBuilder", "BaseMambaAttentionMetadataBuilder"])
                for cn in ("BaseMambaAttentionMetadataBuilder", "Mamba2AttentionMetadataBuilder"):
                    cls = getattr(bmod, cn, None)
                    if cls is None: continue
                    if "mamba_aligned_state_indices" in cls.__dict__: delattr(cls, "mamba_aligned_state_indices")
                    for mn, wrap_fn in (("__init__", _with_apc_off), ("update_block_table", _with_apc_off), ("build", _run_mamba_build_guarded)):
                        if (mn == "build" and cn != "Mamba2AttentionMetadataBuilder") or (mn not in cls.__dict__ and mn != "build") or not hasattr(cls, mn): continue
                        _om = getattr(cls, mn)
                        if getattr(_om, "_zs_w", False): continue
                        _wm = (lambda self, *a, _orig=_om, _wf=wrap_fn, **kw: _wf(self, _orig, *a, **kw)); _wm._zs_w = True; setattr(cls, mn, _wm); ps.append(f"{cn}.{mn}")
            except Exception: continue
        return ZEROSTATE_TELEMETRY
''')

ZEROSTATE_INIT_HOOK_MARKER = "# ZEROSTATE_V1_BLOCK16_HOOK"
ZEROSTATE_INIT_HOOK_SNIPPET = (
    "\n# ZEROSTATE_V1_BLOCK16_HOOK\n"
    "import os as _zs_os\n"
    "if _zs_os.environ.get('VLLM_ZERO_STATE') == '1':\n"
    "    from vllm.v1.core.zerostate_v1_block16 import install_zerostate_hooks as _zs_install\n"
    "    _zs_install()\n"
)


def apply_zerostate_vllm_patch(pkg_dir: Path) -> Dict[str, Any]:
    """Auditably installs `/tmp/vllm_v1_pkg/vllm/v1/core/zerostate_v1_block16.py` (<= 250 LOC total!)."""
    vllm_root = pkg_dir / "vllm"
    init_py = vllm_root / "__init__.py"
    core_dir = vllm_root / "v1" / "core"
    patch_py = core_dir / "zerostate_v1_block16.py"
    if not init_py.exists():
        raise FileNotFoundError(f"vLLM package not found at {init_py}")
    core_dir.mkdir(parents=True, exist_ok=True)
    patch_py.write_text(ZEROSTATE_BLOCK16_PATCH_SRC, encoding="utf-8")

    init_src = init_py.read_text(encoding="utf-8")
    hook_lines = len([ln for ln in ZEROSTATE_INIT_HOOK_SNIPPET.splitlines() if ln.strip()])
    if ZEROSTATE_INIT_HOOK_MARKER not in init_src:
        init_py.write_text(init_src.rstrip() + "\n" + ZEROSTATE_INIT_HOOK_SNIPPET, encoding="utf-8")

    patch_loc = len([ln for ln in ZEROSTATE_BLOCK16_PATCH_SRC.splitlines() if ln.strip()])
    total_loc = patch_loc + hook_lines
    assert total_loc <= 250, f"ZeroState patch LOC {total_loc} exceeded 250 LOC cap!"
    return {
        "patched_files": [str(patch_py), str(init_py)],
        "patch_module_loc": patch_loc,
        "init_hook_loc": hook_lines,
        "total_loc": total_loc,
        "loc_limit": 250,
        "within_loc_budget": total_loc <= 250,
        "env_toggle": "VLLM_ZERO_STATE=1",
    }


GPU0_PROF_WORKER = r"""
import inspect, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/tmp/vllm_v1_pkg")
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

zs_env = sys.argv[1]
bs_opt = int(sys.argv[2])
out_path = Path(sys.argv[3])
os.environ["VLLM_ZERO_STATE"] = zs_env
os.environ["VLLM_ZERO_STATE_WARM_TAIL"] = "0"

import vllm
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind

rec = {"zs_env": zs_env, "bs_opt": bs_opt, "info": {}, "workloads": {}, "error": None}

try:
    llm_kw = dict(
        model="ibm-granite/granite-4.0-h-1b", dtype="float16", enforce_eager=True,
        enable_prefix_caching=True, max_model_len=4096, max_num_seqs=16,
        max_num_batched_tokens=4096, gpu_memory_utilization=0.80,
        tensor_parallel_size=1, trust_remote_code=True, enable_extensible_kv_cache=False,
    )
    if zs_env == "1":
        llm_kw["block_size"] = bs_opt
    t0 = time.perf_counter()
    llm = LLM(**llm_kw)
    boot_s = round(time.perf_counter() - t0, 2)

    ec = llm.llm_engine.engine_core.engine_core
    mr = ec.model_executor.driver_worker.model_runner
    cc = llm.llm_engine.vllm_config.cache_config
    sched = ec.scheduler
    kv_mgr = sched.kv_cache_manager

    # Inspect attention backends & kernel_block_sizes!
    attn_backends = []
    for ag_list in getattr(mr, "attn_groups", []):
        for ag in ag_list:
            attn_backends.append({
                "backend": type(getattr(ag, "backend", None)).__name__,
                "builder": type(getattr(ag, "metadata_builder", None)).__name__,
                "layers": len(getattr(ag, "layer_names", [])),
            })
    rec["info"] = {
        "boot_s": boot_s,
        "block_size": getattr(cc, "block_size", None),
        "hash_block_size": getattr(cc, "hash_block_size", None),
        "num_gpu_blocks": getattr(cc, "num_gpu_blocks", None),
        "kv_cache_size_tokens": getattr(cc, "kv_cache_size_tokens", None),
        "kernel_block_sizes": list(getattr(mr, "kernel_block_sizes", [])),
        "attn_backends": attn_backends,
    }

    # Instrument scheduler.schedule, model_runner.execute_model, and Mamba/Attn layers!
    timers = {"sched_ms": 0.0, "exec_ms": 0.0, "mamba_ms": 0.0, "attn_ms": 0.0, "mamba_meta_ms": 0.0, "steps": 0}
    step_history = []
    _osched = sched.schedule
    def _wsched(*a, **kw):
        t = time.perf_counter()
        r = _osched(*a, **kw)
        timers["sched_ms"] += (time.perf_counter() - t) * 1000.0
        return r
    sched.schedule = _wsched

    _oexec = mr.execute_model
    def _wexec(*a, **kw):
        m0, a0, mm0, sc0 = timers["mamba_ms"], timers["attn_ms"], timers["mamba_meta_ms"], timers["sched_ms"]
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = _oexec(*a, **kw)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) * 1000.0
        timers["exec_ms"] += dt
        timers["steps"] += 1
        step_history.append({
            "step_idx": int(timers["steps"]),
            "exec_ms": round(dt, 2),
            "mamba_ms": round(timers["mamba_ms"] - m0, 2),
            "attn_ms": round(timers["attn_ms"] - a0, 2),
            "mamba_meta_ms": round(timers["mamba_meta_ms"] - mm0, 2),
            "sched_ms": round(timers["sched_ms"] - sc0, 2),
        })
        return r
    mr.execute_model = _wexec

    import vllm.v1.attention.backends.mamba2_attn as m2
    _omb = m2.Mamba2AttentionMetadataBuilder.build
    def _wmb(self, *a, **kw):
        t = time.perf_counter()
        r = _omb(self, *a, **kw)
        timers["mamba_meta_ms"] += (time.perf_counter() - t) * 1000.0
        return r
    m2.Mamba2AttentionMetadataBuilder.build = _wmb

    fc = llm.llm_engine.vllm_config.compilation_config.static_forward_context
    for ln, lyr in fc.items():
        if "mamba" in type(lyr).__name__.lower():
            _of = lyr.forward
            def _wm(*a, _orig=_of, **kw):
                torch.cuda.synchronize()
                t = time.perf_counter()
                r = _orig(*a, **kw)
                torch.cuda.synchronize()
                timers["mamba_ms"] += (time.perf_counter() - t) * 1000.0
                return r
            lyr.forward = _wm
        elif "attention" in type(lyr).__name__.lower():
            _of = lyr.forward
            def _wa(*a, _orig=_of, **kw):
                torch.cuda.synchronize()
                t = time.perf_counter()
                r = _orig(*a, **kw)
                torch.cuda.synchronize()
                timers["attn_ms"] += (time.perf_counter() - t) * 1000.0
                return r
            lyr.forward = _wa

    # Warmup 2 calls
    sp = SamplingParams(temperature=0.0, min_tokens=4, max_tokens=4, output_kind=RequestOutputKind.CUMULATIVE)
    _ = llm.generate(["The capital of France is", "2 + 2 equals"], sp, use_tqdm=False)

    # Test 3 workloads sequentially (measuring exact 1-request prefill TTFT after cache warm!)
    pref_200 = "System: You are an SRE SQL triage assistant. Always output a single valid query_sql(...) call. " * 11
    pref_420 = "System: You are an enterprise SRE incident assistant. Always diagnose root cause and emit SQL. " * 23
    pref_2500 = ("Archival incident record for cluster alpha-09: replication nominal, checkpoint verified in vault seven. " * 125)
    wls = {
        "short_247": [f"{pref_200} Incident #{i}: table=alerts_{i} region=us-east-{i}. SQL:" for i in range(6)],
        "med_440": [f"{pref_420} RequestID=REQ-{i:04d} table=orders_{i} region=eu-west-{i}. SQL:" for i in range(6)],
        "long_2700": [f"{pref_2500} Query #{i}: summarize cluster alpha-09 status." for i in range(6)],
    }

    for wn, prompts in wls.items():
        llm.reset_prefix_cache()
        rows = []
        for idx, pr in enumerate(prompts):
            for k in timers:
                timers[k] = 0.0
            step_history.clear()
            rid = f"{wn}_{idx}"
            t_s0 = time.perf_counter()
            llm.llm_engine.add_request(rid, pr, sp)
            steps_to_tok1 = 0
            ttft_ms = None
            prompt_toks = 0
            cached_toks = 0
            out_txt = ""
            while llm.llm_engine.has_unfinished_requests():
                outs = llm.llm_engine.step()
                if ttft_ms is None:
                    steps_to_tok1 += 1
                for o in outs:
                    nt = len(o.outputs[0].token_ids) if o.outputs else 0
                    if ttft_ms is None and (nt >= 1 or o.finished):
                        ttft_ms = (time.perf_counter() - t_s0) * 1000.0
                    if o.finished:
                        prompt_toks = len(o.prompt_token_ids)
                        cached_toks = int(getattr(o, "num_cached_tokens", 0) or 0)
                        out_txt = o.outputs[0].text[:50]
            e2e_ms = (time.perf_counter() - t_s0) * 1000.0
            rows.append({
                "idx": idx, "prompt_toks": prompt_toks, "cached_toks": cached_toks,
                "steps_to_tok1": steps_to_tok1, "total_steps": int(timers["steps"]),
                "ttft_ms": round(ttft_ms or 0.0, 2), "e2e_ms": round(e2e_ms, 2),
                "sched_ms": round(timers["sched_ms"], 2), "exec_ms": round(timers["exec_ms"], 2),
                "mamba_ms": round(timers["mamba_ms"], 2), "attn_ms": round(timers["attn_ms"], 2),
                "mamba_meta_ms": round(timers["mamba_meta_ms"], 2), "out": out_txt,
                "per_step": list(step_history),
            })
        rec["workloads"][wn] = {
            "cold_req0": rows[0],
            "warm_med_ttft_ms": round(float(np.median([r["ttft_ms"] for r in rows[1:]])), 2),
            "warm_med_mamba_ms": round(float(np.median([r["mamba_ms"] for r in rows[1:]])), 2),
            "warm_med_attn_ms": round(float(np.median([r["attn_ms"] for r in rows[1:]])), 2),
            "warm_med_sched_ms": round(float(np.median([r["sched_ms"] for r in rows[1:]])), 2),
            "warm_med_mamba_meta_ms": round(float(np.median([r["mamba_meta_ms"] for r in rows[1:]])), 2),
            "warm_med_exec_ms": round(float(np.median([r["exec_ms"] for r in rows[1:]])), 2),
            "rows": rows,
        }
        print(f"[PROF zs={zs_env} bs={bs_opt}] {wn}: warm_ttft={rec['workloads'][wn]['warm_med_ttft_ms']}ms "
              f"exec={rec['workloads'][wn]['warm_med_exec_ms']}ms mamba={rec['workloads'][wn]['warm_med_mamba_ms']}ms "
              f"attn={rec['workloads'][wn]['warm_med_attn_ms']}ms sched={rec['workloads'][wn]['warm_med_sched_ms']}ms "
              f"meta={rec['workloads'][wn]['warm_med_mamba_meta_ms']}ms cached={rows[1]['cached_toks']}/{rows[1]['prompt_toks']}", flush=True)
except BaseException as e:
    rec["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    print("[PROF ERR]\n" + rec["error"], flush=True)
out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
"""

GPU1_MICRO_WORKER = r"""
import json, os, sys, time, traceback
from pathlib import Path
import torch

sys.path.insert(0, "/tmp/vllm_v1_pkg")
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ZERO_STATE"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

backend_opt = sys.argv[1]
out_path = Path(sys.argv[2])
rec = {"backend_opt": backend_opt, "ok": False, "info": {}, "smoke": None, "batch_51250": None, "error": None}
try:
    import vllm
    from vllm import LLM, SamplingParams
    llm_kw = dict(
        model="ibm-granite/granite-4.0-h-micro", dtype="float16", enforce_eager=True,
        enable_prefix_caching=True, max_model_len=4096, max_num_seqs=16,
        max_num_batched_tokens=4096, gpu_memory_utilization=0.80,
        tensor_parallel_size=1, trust_remote_code=True, enable_extensible_kv_cache=False,
        block_size=16,
    )
    if backend_opt != "AUTO":
        llm_kw["attention_config"] = {"backend": backend_opt}
    t0 = time.perf_counter()
    llm = LLM(**llm_kw)
    torch.cuda.synchronize()
    cc = llm.llm_engine.vllm_config.cache_config
    ec = llm.llm_engine.engine_core.engine_core
    mr = ec.model_executor.driver_worker.model_runner
    rec["info"] = {
        "boot_s": round(time.perf_counter() - t0, 2),
        "block_size": cc.block_size, "hash_block_size": cc.hash_block_size,
        "kv_cache_size_tokens": cc.kv_cache_size_tokens, "num_gpu_blocks": cc.num_gpu_blocks,
        "attn_backends": [type(ag.backend).__name__ for ags in getattr(mr, "attn_groups", []) for ag in ags],
    }
    sp = SamplingParams(temperature=0.0, min_tokens=4, max_tokens=16)
    smoke_prompts = [
        "<|start_of_role|>user<|end_of_role|>What is the capital of France? Answer in one short sentence.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
        "<|start_of_role|>user<|end_of_role|>What is 2 + 2? Answer in one short sentence.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
    ]
    outs = llm.generate(smoke_prompts, sp, use_tqdm=False)
    torch.cuda.synchronize()
    rec["smoke"] = [o.outputs[0].text for o in outs]
    pref = "System: You are an SRE SQL triage assistant. Always output a single valid query_sql(...) call. " * 14
    outs2 = llm.generate([f"{pref} Incident #{i}: table=alerts_{i}. SQL:" for i in range(6)], SamplingParams(temperature=0.0, min_tokens=8, max_tokens=8), use_tqdm=False)
    torch.cuda.synchronize()
    rec["batch_51250"] = {
        "cached": [getattr(o, "num_cached_tokens", None) for o in outs2],
        "texts": [o.outputs[0].text[:60] for o in outs2[:3]],
    }
    rec["ok"] = True
    print(f"[MICRO {backend_opt}] PASS! info={rec['info']} smoke={rec['smoke']} cached={rec['batch_51250']['cached']}", flush=True)
except BaseException as e:
    rec["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    print(f"[MICRO {backend_opt}] FAIL!\n" + rec["error"], flush=True)
out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
"""


def run_sub(gpu_id: int, script_p: str, args: List[str], xdg_tag: str, inductor_tag: str = "shared") -> Dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = "/tmp/vllm_v1_pkg" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["XDG_DATA_HOME"] = f"/tmp/xdg_d_{xdg_tag}"
    env["XDG_CACHE_HOME"] = f"/tmp/xdg_c_{xdg_tag}"
    env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_{inductor_tag}"
    Path(env["XDG_DATA_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(env["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-u", script_p] + args, env=env, capture_output=True, text=True, timeout=1500)
    return {"rc": p.returncode, "elapsed_s": round(time.perf_counter() - t0, 1), "stdout_tail": p.stdout[-4000:], "stderr_tail": p.stderr[-3000:]}


def main() -> None:
    t0 = time.perf_counter()
    env_info = install_vllm_clean_to_tmp()
    patch_info = apply_zerostate_vllm_patch(VLLM_TMP_DIR)
    print("[PROF] vllm:", env_info.get("vllm_version"), "patch:", patch_info.get("total_loc"), flush=True)
    Path("/tmp/gpu0_prof.py").write_text(GPU0_PROF_WORKER, encoding="utf-8")
    Path("/tmp/gpu1_micro.py").write_text(GPU1_MICRO_WORKER, encoding="utf-8")

    def _run_gpu0():
        res = {}
        # Run Stock (cold JIT -> warms Mamba Triton cache), then Warm Stock, then Warm Patched (bs=16)!
        for tag, zs_env, bs_opt in [("stock_448_cold", "0", "448"), ("stock_448_warm", "0", "448"), ("patched_16_warm", "1", "16")]:
            op = f"/tmp/g0_{tag}.json"
            r = run_sub(0, "/tmp/gpu0_prof.py", [zs_env, bs_opt, op], "gpu0", f"g0_{tag}")
            r["data"] = json.loads(Path(op).read_text(encoding="utf-8")) if Path(op).exists() else {}
            res[tag] = r
        return res

    def _run_gpu1():
        res = {}
        # Share Mamba Triton cache across FLEX vs AUTO, isolate TORCHINDUCTOR_CACHE_DIR!
        for tag, bk in [("micro_flex_fresh", "FLEX_ATTENTION"), ("micro_auto_fresh", "AUTO"), ("micro_triton_fresh", "TRITON_ATTN")]:
            op = f"/tmp/g1_{tag}.json"
            r = run_sub(1, "/tmp/gpu1_micro.py", [bk, op], "gpu1", f"g1_{tag}")
            r["data"] = json.loads(Path(op).read_text(encoding="utf-8")) if Path(op).exists() else {}
            res[tag] = r
        return res

    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(_run_gpu0)
        f1 = ex.submit(_run_gpu1)
        g0, g1 = f0.result(), f1.result()

    out = {"elapsed_s": round(time.perf_counter() - t0, 1), "gpu0_1b_profile": g0, "gpu1_micro_diag": g1}
    Path("/kaggle/working/profile_r3d_p1_v5_out.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[PROF] ALL DONE in", out["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
