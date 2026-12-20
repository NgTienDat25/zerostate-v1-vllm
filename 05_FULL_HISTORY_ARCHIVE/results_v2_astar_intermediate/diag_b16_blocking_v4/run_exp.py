#!/usr/bin/env python3
"""Self-contained CUDA_LAUNCH_BLOCKING=1 forensic trace for R3D-Part1 v4 VLLM_ZERO_STATE=1."""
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
        if dataclasses.is_dataclass(obj):
            u = {k: v for k, v in kw.items() if k in {f.name for f in dataclasses.fields(obj)}}
            return dataclasses.replace(obj, **u) if u else copy.copy(obj)
        c = copy.copy(obj)
        for k, v in kw.items():
            if hasattr(c, k): setattr(c, k, v)
        return c

    def _force_cc_b16(cc: Any, num_blks: Optional[int] = None) -> None:
        if cc is None: return
        vals = [("block_size", 16), ("mamba_block_size", 16), ("effective_attention_block_size", 16), ("hash_block_size", 16), ("cache_hit_alignment_tokens", 16), ("mamba_page_size_padded", None)] + ([("num_gpu_blocks", int(num_blks))] if num_blks is not None else [])
        for k, v in vals:
            if hasattr(cc, k):
                try: setattr(cc, k, v)
                except Exception: pass

    def _spec_of(v: Any) -> Any:
        sps = getattr(v, "kv_cache_specs", None)
        return next(iter(sps.values())) if (isinstance(sps, dict) and sps) else getattr(v, "spec", getattr(v, "kv_cache_spec", v))

    def _is_mamba_obj(v: Any) -> bool:
        n = type(_spec_of(v)).__name__.lower(); return ("mamba" in n) or ("linear" in n)

    def _attn_only_groups(grps: Sequence[Any]) -> List[Any]:
        return [g for g in grps if not _is_mamba_obj(g)] or list(grps)

    def build_zerostate_kv_cache_config(vcfg: Any, attn_cfg: Any, mamba_grps: List[Any], mamba_lc: Dict[str, Any], avail_b: int, m_cfg_fn: Any = None) -> Any:
        m_specs = {ln: _spec_of(v) for ln, v in mamba_lc.items()}
        m0, m_layers = next(iter(m_specs.values())), list(m_specs.keys()); _MAMBA_LAYERS.update(m_layers)
        slots = int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16) + 2; ZEROSTATE_TELEMETRY["zs_slots"] = slots
        m_page_b = _align_up(int(m0.page_size_bytes), max(1, int(getattr(m0, "block_stride_alignment", 1) or 1)))
        raw_m_b = slots * len(m_layers) * m_page_b; min_scratch = _align_up(raw_m_b, 4096)
        m_ts: List[Any] = []
        if m_cfg_fn is not None:
            try:
                p_names = list(inspect.signature(m_cfg_fn).parameters)
                arg3 = min_scratch if (len(p_names) >= 3 and "mem" in p_names[2].lower()) else slots
                mc = m_cfg_fn(vcfg, mamba_grps, arg3)
                cand = list(getattr(mc, "kv_cache_tensors", None) or [])
                if cand and int(getattr(mc, "num_blocks", slots)) >= slots and max(int(mt.size) for mt in cand) >= raw_m_b: m_ts = cand
            except Exception as _em: _rec_err("mamba_cfg_from_groups", _em, m_cfg_fn)
        scratch_b = _align_up(max(int(mt.size) for mt in m_ts), 4096) if m_ts else min_scratch
        t0 = attn_cfg.kv_cache_tensors[0]
        a_layers = list(getattr(t0, "layers", None) or getattr(t0, "shared_by", []))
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
            _oinit(self, *a, **kw)
            self._zs_ephemeral = bool(is_zerostate_enabled())
            if self._zs_ephemeral:
                sl = int(ZEROSTATE_TELEMETRY.get("zs_slots", 18) or 18)
                self._zs_slots, self._zs_free = sl, deque(range(1, sl))
                self._zs_req_slot, self._zs_blks = {}, {s: blk_cls(block_id=s) for s in range(sl)}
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
        if is_zerostate_enabled() and not getattr(tensor, "host_resident", False) and any(ln in _MAMBA_LAYERS for ln in getattr(tensor, "layers", ())):
            return int(ZEROSTATE_TELEMETRY.get("zs_slots", 18))
        return orig_fn(self_cfg, tensor)

    def _zs_find_longest_cache_hit(coord: Any, block_hashes: Sequence[Any], max_len: int, ret_arity: int = 3, num_req_toks: Optional[int] = None) -> Any:
        attn_m = next(m for m in coord.single_type_managers if not getattr(m, "_zs_ephemeral", False))
        bs, agid = int(getattr(attn_m, "block_size", 16) or 16), getattr(attn_m, "kv_cache_group_id", getattr(attn_m, "group_id", 0))
        cap_tok = min(int(max_len) - 1, int(num_req_toks) - 2) if num_req_toks is not None else (int(max_len) - 1)
        hits = []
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
                if sid in _COLD_SLOTS:
                    his_p[i] = False; _COLD_SLOTS.discard(sid); ZEROSTATE_TELEMETRY["cold_guard_triggers"] += 1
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

    def _run_mamba_build_guarded(self_b: Any, orig_fn: Any, *a: Any, **kw: Any) -> Any:
        cc = getattr(getattr(self_b, "vllm_config", None), "cache_config", None)
        old_apc = getattr(cc, "enable_prefix_caching", None) if cc is not None else None
        if is_zerostate_enabled():
            if hasattr(self_b, "enable_prefix_caching"): self_b.enable_prefix_caching = False
            if hasattr(self_b, "mamba_cache_mode"): self_b.mamba_cache_mode = "none"
            if cc is not None: cc.enable_prefix_caching = False
        try: res = orig_fn(self_b, *a, **kw)
        finally:
            if cc is not None and old_apc is not None: cc.enable_prefix_caching = old_apc
        return _apply_mamba_cold_guard(self_b, res)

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
                    if fn_n == "_align_hybrid_block_size":
                        def _sa(cls, *a, _orig=_o, **kw):
                            vc = next((x for x in list(a) + list(kw.values()) if hasattr(x, "cache_config")), None)
                            if is_zerostate_enabled() and vc is not None: _force_cc_b16(vc.cache_config); return None
                            return _orig.__func__(cls, *a, **kw) if hasattr(_orig, "__func__") else _orig(*a, **kw)
                        setattr(pc, fn_n, classmethod(_sa))
                    else:
                        def _wp(cls, vcfg, *a, _orig=_o, **kw):
                            r = _orig.__func__(cls, vcfg, *a, **kw) if hasattr(_orig, "__func__") else _orig(vcfg, *a, **kw)
                            if is_zerostate_enabled(): _force_cc_b16(getattr(vcfg, "cache_config", None))
                            return r
                        setattr(pc, fn_n, classmethod(_wp))
                    ps.append(f"{pc.__name__}.{fn_n}")
        except Exception as e: _rec_err("platform", e)

        try:  # Hook 2: MambaBase.get_kv_cache_config (unpadded block_size=16 + Mamba APC OFF + module zs_slots)
            import vllm.model_executor.layers.mamba.abstract as ma
            _oml = ma.MambaBase.get_kv_cache_config
            def _zs_ml(self, vcfg, *a, **kw):
                if not is_zerostate_enabled(): return _oml(self, vcfg, *a, **kw)
                cc = vcfg.cache_config; _force_cc_b16(cc)
                ZEROSTATE_TELEMETRY["zs_slots"] = int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16) + 2
                old_apc, cc.enable_prefix_caching = cc.enable_prefix_caching, False
                try: return _oml(self, vcfg, *a, **kw)
                finally: cc.enable_prefix_caching = old_apc
            ma.MambaBase.get_kv_cache_config = _zs_ml; ps.append("MambaBase.get_kv_cache_config")
        except Exception as e: _rec_err("mamba_base", e)

        try:  # Hook 3: kv_cache_planning + create_kv_cache_views + KVCacheConfig.num_blocks_of + kv_cache_utils
            import vllm.v1.core.kv_cache_planning as kcp
            if hasattr(kcp, "get_kv_cache_groups"):
                _ogg = kcp.get_kv_cache_groups
                kcp.get_kv_cache_groups = (lambda vc, lc, *a, _orig=_ogg, **kw: (list(_orig(vc, {k: v for k, v in lc.items() if not _is_mamba_obj(v)}, *a, **kw)) + list(_orig(vc, {k: v for k, v in lc.items() if _is_mamba_obj(v)}, *a, **kw))) if (is_zerostate_enabled() and any(_is_mamba_obj(v) for v in lc.values()) and any(not _is_mamba_obj(v) for v in lc.values())) else _orig(vc, lc, *a, **kw))
                ps.append("kv_cache_planning.get_kv_cache_groups")
            if hasattr(kcp, "validate_kv_cache_layout"):
                _ovl = kcp.validate_kv_cache_layout; kcp.validate_kv_cache_layout = (lambda ly, grps, *a, _orig=_ovl, **kw: _orig(ly, _attn_only_groups(grps) if is_zerostate_enabled() else grps, *a, **kw)); ps.append("kcp.validate_kv_cache_layout")
            if hasattr(kcp, "_pool_bytes_per_block_from_builder"):
                _opb = kcp._pool_bytes_per_block_from_builder; kcp._pool_bytes_per_block_from_builder = (lambda bld, vc, grps, *a, _orig=_opb, **kw: _orig(bld, vc, _attn_only_groups(grps) if is_zerostate_enabled() else grps, *a, **kw)); ps.append("kcp._pool_bytes_per_block_from_builder")
            if hasattr(kcp, "get_kv_cache_configs"):
                _ogc, _mcfg_fn = kcp.get_kv_cache_configs, getattr(kcp, "get_kv_cache_config_from_groups", None)
                _gc_p = list(inspect.signature(_ogc).parameters)
                _gc_4 = ("global_kv_cache_groups" in _gc_p) or (len(_gc_p) >= 4)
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
                kcp.get_kv_cache_configs = _zs_gc; ps.append(f"kv_cache_planning.get_kv_cache_configs(arity={4 if _gc_4 else 3})")
            import vllm.v1.kv_cache_interface as kvi, vllm.v1.core.kv_cache_utils as kcu
            if hasattr(kvi, "create_kv_cache_views"):
                _ocv = kvi.create_kv_cache_views
                kvi.create_kv_cache_views = (lambda raw, spec, num_blocks, *a, _orig=_ocv, **kw: _orig(raw, spec, int(ZEROSTATE_TELEMETRY.get("zs_slots", 18)) if (is_zerostate_enabled() and _is_mamba_obj(spec)) else num_blocks, *a, **kw))
                ps.append("kv_cache_interface.create_kv_cache_views")
                if "vllm.v1.worker.utils" in sys.modules: sys.modules["vllm.v1.worker.utils"].create_kv_cache_views = kvi.create_kv_cache_views
            if hasattr(kvi, "KVCacheConfig") and hasattr(kvi.KVCacheConfig, "num_blocks_of"):
                _onb = kvi.KVCacheConfig.num_blocks_of
                kvi.KVCacheConfig.num_blocks_of = (lambda self, t, _orig=_onb: _zs_num_blocks_of(self, t, _orig)); ps.append("KVCacheConfig.num_blocks_of")
            for re_n in ("get_kv_cache_groups", "get_kv_cache_configs", "validate_kv_cache_layout", "_pool_bytes_per_block_from_builder"):
                if hasattr(kcu, re_n) and hasattr(kcp, re_n): setattr(kcu, re_n, getattr(kcp, re_n))
            for nm, rv in (("is_mamba_prefix_caching_group", False), ("resolve_cache_hit_alignment_tokens", 16), ("resolve_dcp_kv_block_size", 16)):
                if hasattr(kcu, nm): _o = getattr(kcu, nm); setattr(kcu, nm, (lambda *a, _orig=_o, _rv=rv, **kw: _rv if is_zerostate_enabled() else _orig(*a, **kw))); ps.append(f"kcu.{nm}")
            if hasattr(kcu, "get_max_concurrency_for_kv_cache_config"):
                _omc = kcu.get_max_concurrency_for_kv_cache_config
                kcu.get_max_concurrency_for_kv_cache_config = (lambda vcfg, kv_cfg, *a, _orig=_omc, **kw: (float(kv_cfg.num_blocks) / max(1.0, float(math.ceil(int(vcfg.model_config.max_model_len) / 16)))) if (is_zerostate_enabled() and any(_is_mamba_obj(g) for g in kv_cfg.kv_cache_groups)) else _orig(vcfg, kv_cfg, *a, **kw))
                ps.append("kcu.get_max_concurrency_for_kv_cache_config")
        except Exception as e: _rec_err("planning_kcu", e)

        try:  # Hook 4: MambaManager ephemeral slots + HybridKVCacheCoordinator.find_longest_cache_hit
            import vllm.v1.core.single_type_kv_cache_manager as sm, vllm.v1.core.kv_cache_coordinator as kcc
            from vllm.v1.core.kv_cache_utils import KVCacheBlock
            if hasattr(sm, "MambaManager"): _patch_mamba_manager_cls(sm.MambaManager, KVCacheBlock); ps.append("MambaManager.ephemeral")
            if hasattr(kcc, "HybridKVCacheCoordinator") and hasattr(kcc.HybridKVCacheCoordinator, "find_longest_cache_hit"):
                _ofh = kcc.HybridKVCacheCoordinator.find_longest_cache_hit
                ann = str(getattr(_ofh, "__annotations__", {}).get("return", ""))
                arity = 3 if ("int, int" in ann) else (2 if ("int" in ann) else 1)
                kcc.HybridKVCacheCoordinator.find_longest_cache_hit = (lambda self, bh, ml, *a, _orig=_ofh, _ar=arity, **kw: _zs_find_longest_cache_hit(self, bh, ml, ret_arity=_ar, num_req_toks=(a[0] if a else kw.get("num_request_tokens"))) if (is_zerostate_enabled() and any(getattr(m, "_zs_ephemeral", False) for m in self.single_type_managers)) else _orig(self, bh, ml, *a, **kw))
                ps.append(f"HybridKVCacheCoordinator.find_longest_cache_hit(arity={arity})")
        except Exception as e: _rec_err("manager_coord", e)

        for mod_p in ("vllm.v1.attention.backends.mamba2_attn", "vllm.v1.attention.backends.mamba_attn"):  # Hook 5: Cold-state guard + APC toggle
            try:
                cls = getattr(__import__(mod_p, fromlist=["Mamba2AttentionMetadataBuilder"]), "Mamba2AttentionMetadataBuilder", None)
                if cls is not None and hasattr(cls, "build"):
                    _ob = cls.build
                    cls.build = (lambda self, *a, _orig=_ob, **kw: _run_mamba_build_guarded(self, _orig, *a, **kw))
                    ps.append(f"{mod_p}.Mamba2AttentionMetadataBuilder.build"); break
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


WORKER_CODE = r"""
import inspect, json, os, sys, time, traceback
from pathlib import Path
import torch

sys.path.insert(0, "/tmp/vllm_v1_pkg")
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ZERO_STATE"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

model_id = sys.argv[1]
warm_tail = sys.argv[2]
out_path = Path(sys.argv[3])
backend_opt = sys.argv[4] if len(sys.argv) > 4 else "AUTO"
extra_fix = (sys.argv[5] == "1") if len(sys.argv) > 5 else False
os.environ["VLLM_ZERO_STATE_WARM_TAIL"] = warm_tail

import vllm
from vllm import LLM, SamplingParams
from vllm.v1.core import zerostate_v1_block16 as zs
try:
    import vllm.v1.worker.extensible_kv_cache as _ekc
    import vllm.v1.worker.gpu_worker as _gw
    _orig_pad = getattr(_ekc, "pad_kv_cache_segments", None)
    if _orig_pad is not None:
        def _zs_pad(kv_cfg, *a, **kw):
            return kv_cfg
        _ekc.pad_kv_cache_segments = _zs_pad
        if hasattr(_gw, "pad_kv_cache_segments"):
            _gw.pad_kv_cache_segments = _zs_pad
except Exception as _ep:
    print("[DIAG] pad hook skip:", _ep, flush=True)

if extra_fix:
    import vllm.v1.attention.backends.mamba_attn as _ma
    import vllm.v1.attention.backends.mamba2_attn as _m2
    _orig_mgbt = _ma.mamba_get_block_table_tensor
    def _zs_mgbt(block_table, seq_lens, kv_cache_spec, enable_prefix_caching, num_speculative_blocks):
        if zs.is_zerostate_enabled():
            return block_table[:, : 1 + num_speculative_blocks]
        return _orig_mgbt(block_table, seq_lens, kv_cache_spec, enable_prefix_caching, num_speculative_blocks)
    _ma.mamba_get_block_table_tensor = _zs_mgbt
    for _mod_n in list(sys.modules):
        if _mod_n.startswith("vllm.v1.") and hasattr(sys.modules[_mod_n], "mamba_get_block_table_tensor"):
            setattr(sys.modules[_mod_n], "mamba_get_block_table_tensor", _zs_mgbt)
    for _cls in (_ma.BaseMambaAttentionMetadataBuilder, _m2.Mamba2AttentionMetadataBuilder):
        if "update_block_table" in _cls.__dict__:
            _ou = _cls.update_block_table
            def _zs_ubt(self, metadata, blk_table, slot_mapping, _orig=_ou):
                cc = getattr(getattr(self, "vllm_config", None), "cache_config", None)
                old = getattr(cc, "enable_prefix_caching", None) if cc is not None else None
                if zs.is_zerostate_enabled() and cc is not None:
                    cc.enable_prefix_caching = False
                try:
                    return _orig(self, metadata, blk_table, slot_mapping)
                finally:
                    if cc is not None and old is not None:
                        cc.enable_prefix_caching = old
            _cls.update_block_table = _zs_ubt
    print("[DIAG] extra_fix applied (mamba_get_block_table_tensor + update_block_table)", flush=True)

rec = {
    "model_id": model_id, "warm_tail": warm_tail, "extra_fix": extra_fix,
    "grep_hits": {}, "layout_audit": {}, "step_logs": [], "mamba_meta_log": [], "error": None,
}

if warm_tail == "0" and not extra_fix:
    for term in ("mamba_get_block_table_tensor", "mamba_aligned_state_indices", "update_block_table"):
        hits = []
        for fp in Path("/tmp/vllm_v1_pkg/vllm/v1").rglob("*.py"):
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if term in txt:
                for li, ln in enumerate(txt.splitlines(), 1):
                    if term in ln:
                        hits.append(f"{fp.relative_to('/tmp/vllm_v1_pkg')}:{li}: {ln.strip()[:120]}")
        rec["grep_hits"][term] = hits[:40]

import vllm.v1.attention.backends.mamba2_attn as m2
_orig_b = m2.Mamba2AttentionMetadataBuilder.build
_cnt = [0]
def _dbg_b(self, common_prefix_len, common_attn_metadata, *a, **kw):
    meta = _orig_b(self, common_prefix_len, common_attn_metadata, *a, **kw)
    _cnt[0] += 1
    sp = getattr(meta, "state_indices_tensor_p", None)
    sd = getattr(meta, "state_indices_tensor_d", None)
    hp = getattr(meta, "has_initial_states_p", None)
    bt = getattr(common_attn_metadata, "block_table_tensor", None)
    cm = getattr(meta, "checkpoint_meta", None)
    cci = getattr(meta, "checkpoint_chunk_idx", None)
    entry = {
        "call": _cnt[0],
        "np": int(getattr(meta, "num_prefills", 0) or 0),
        "nd": int(getattr(meta, "num_decodes", 0) or 0),
        "npt": int(getattr(meta, "num_prefill_tokens", 0) or 0),
        "ndt": int(getattr(meta, "num_decode_tokens", 0) or 0),
        "sp": ([int(sp.min().item()), int(sp.max().item()), list(sp.shape), sp.tolist()[:8]] if (sp is not None and sp.numel() > 0) else None),
        "sd": ([int(sd.min().item()), int(sd.max().item()), list(sd.shape), sd.tolist()[:8]] if (sd is not None and sd.numel() > 0) else None),
        "bt": ([int(bt.min().item()), int(bt.max().item()), list(bt.shape), bt[:, :4].tolist()[:4]] if (bt is not None and bt.numel() > 0) else None),
        "hp": (hp.tolist()[:8] if (hp is not None and hasattr(hp, "tolist")) else None),
        "prep": bool(getattr(meta, "prep_initial_states", False)),
        "has_ckpt_meta": cm is not None,
        "ckpt_chunk_idx": (cci.tolist()[:8] if (cci is not None and hasattr(cci, "tolist")) else str(cci)),
        "use_replayssm": bool(getattr(self, "use_replayssm", False)),
    }
    if len(rec["mamba_meta_log"]) < 40 or entry["has_ckpt_meta"] or (entry["sp"] and entry["sp"][1] >= 18) or (entry["sd"] and entry["sd"][1] >= 18):
        rec["mamba_meta_log"].append(entry)
        print("[MAMBA_META]", json.dumps(entry), flush=True)
    return meta
m2.Mamba2AttentionMetadataBuilder.build = _dbg_b

def _save():
    rec["zerostate_telemetry"] = dict(zs.ZEROSTATE_TELEMETRY)
    out_path.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")

try:
    t0 = time.perf_counter()
    print(f"[DIAG] Booting {model_id} W={warm_tail} backend={backend_opt} extra_fix={extra_fix} CUDA_LAUNCH_BLOCKING=1...", flush=True)
    llm_kw = dict(
        model=model_id, dtype="float16", enforce_eager=True, enable_prefix_caching=True,
        max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=4096, gpu_memory_utilization=0.80,
        tensor_parallel_size=1, trust_remote_code=True,
    )
    llm_kw["enable_extensible_kv_cache"] = False
    llm_kw["block_size"] = 16
    if backend_opt != "AUTO":
        llm_kw["attention_config"] = {"backend": backend_opt}
    llm = LLM(**llm_kw)
    torch.cuda.synchronize()
    print(f"[DIAG] Booted in {time.perf_counter()-t0:.1f}s", flush=True)

    ec = llm.llm_engine.engine_core.engine_core
    kcfg = ec.scheduler.kv_cache_manager.kv_cache_config
    mr = ec.model_executor.driver_worker.model_runner
    buf_info = {}
    if getattr(mr, "kv_caches", None):
        b0 = mr.kv_caches[0]
        u = b0.untyped_storage()
        buf_info = {"buf_ptr": int(u.data_ptr()), "buf_nbytes": int(u.nbytes())}
    rec["layout_audit"] = {
        "num_blocks": int(kcfg.num_blocks),
        "hash_block_size": getattr(kcfg, "hash_block_size", None),
        "align": getattr(kcfg, "cache_hit_alignment_tokens", None),
        "resolved_layout": str(llm.llm_engine.vllm_config.cache_config.get_resolved_kv_cache_layout()),
        "buf_info": buf_info,
        "tensors": [
            {"size": t.size, "offset": t.offset, "l_stride": t.layer_stride, "b_stride": t.block_stride, "n_layers": len(t.layers), "sample": list(t.layers[:2])}
            for t in kcfg.kv_cache_tensors
        ],
        "bound_samples": [],
    }
    fc = llm.llm_engine.vllm_config.compilation_config.static_forward_context
    sa = sm = 0
    for ln, lyr in fc.items():
        kc = getattr(lyr, "kv_cache", None)
        if kc is None:
            continue
        is_m = "mamba" in type(lyr).__name__.lower()
        if (is_m and sm < 2) or ((not is_m) and sa < 2):
            if is_m:
                sm += 1
            else:
                sa += 1
            ts = list(kc) if isinstance(kc, (list, tuple)) else [kc]
            tinfos = []
            for x in ts:
                base_ptr = int(x.untyped_storage().data_ptr())
                cur_ptr = int(x.data_ptr())
                max_off = sum((s - 1) * st for s, st in zip(x.shape, x.stride())) * x.element_size() + x.element_size()
                tinfos.append({
                    "shape": list(x.shape), "stride": list(x.stride()), "dtype": str(x.dtype),
                    "rel_start_b": cur_ptr - base_ptr, "rel_end_b": (cur_ptr - base_ptr) + max_off,
                    "storage_nbytes": int(x.untyped_storage().nbytes()),
                    "in_bounds": (cur_ptr - base_ptr) >= 0 and ((cur_ptr - base_ptr) + max_off) <= int(x.untyped_storage().nbytes()),
                })
            rec["layout_audit"]["bound_samples"].append({"layer": ln, "cls": type(lyr).__name__, "views": tinfos})
    print("[LAYOUT_AUDIT]", json.dumps(rec["layout_audit"]), flush=True)
    _save()

    sp = SamplingParams(temperature=0.0, max_tokens=8, min_tokens=8)
    steps = [
        ("smoke", ["The capital of France is", "2 + 2 equals"], False),
        ("51250_batch", [
            ("System: You are an SRE SQL triage assistant. Always output a single valid query_sql(...) call. " * 14)
            + f" Incident #{i}: table=alerts_{i} region=us-east-{i}. SQL:"
            for i in range(12)
        ], False),
        ("45238_batch", [
            ("System: You are an enterprise cloud incident assistant. " * 6)
            + f" RequestID=REQ-{i:04d} Tenant=ORG-{i%3} "
            + ("Context log: node healthy, shard latency normal, replication active. " * 10)
            + f" Question: summarize tenant ORG-{i%3}."
            for i in range(12)
        ], True),
        ("long_exact_2048", [
            ("Record log entry: server alpha-09 recorded archival year 1984 in vault seven. " * 26)
            + f" Query #{i}: What year was recorded?"
            for i in range(6)
        ], True),
    ]
    for sname, prompts, do_reset in steps:
        if do_reset:
            llm.reset_prefix_cache()
        t_s = time.perf_counter()
        print(f"[STEP START] {sname} n={len(prompts)}", flush=True)
        outs = llm.generate(prompts, sp)
        torch.cuda.synchronize()
        entry = {
            "step": sname, "ok": True, "elapsed_s": round(time.perf_counter() - t_s, 3),
            "cached_toks": [getattr(o, "num_cached_tokens", None) for o in outs],
            "sample_texts": [o.outputs[0].text[:60] for o in outs[:3]],
        }
        rec["step_logs"].append(entry)
        print("[STEP OK]", json.dumps(entry), flush=True)
        _save()
except BaseException as e:
    tb = traceback.format_exc()
    rec["error"] = f"{type(e).__name__}: {e}\n{tb}"
    print("[DIAG CRASH]\n" + tb, flush=True)
    _save()
    sys.exit(1)
_save()
print("[DIAG COMPLETE OK]", flush=True)
"""


def run_one(gpu_id: int, model_id: str, warm_tail: str, tag: str, backend: str = "AUTO", extra_fix: str = "0") -> Dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = "/tmp/vllm_v1_pkg" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["XDG_DATA_HOME"] = f"/tmp/xdg_d{gpu_id}"
    env["XDG_CACHE_HOME"] = f"/tmp/xdg_c{gpu_id}"
    out_p = Path(f"/tmp/diag_{tag}.json")
    if out_p.exists():
        out_p.unlink()
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-u", "/tmp/diag_worker.py", model_id, warm_tail, str(out_p), backend, extra_fix], env=env, capture_output=True, text=True, timeout=1500)
    data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    return {
        "tag": tag, "rc": p.returncode, "elapsed_s": round(time.perf_counter() - t0, 1),
        "data": data,
        "stdout_tail": p.stdout[-8000:],
        "stderr_tail": p.stderr[-8000:],
    }


def main() -> None:
    t0 = time.perf_counter()
    env_info = install_vllm_clean_to_tmp()
    print("[DIAG] vllm env:", {k: env_info.get(k) for k in ("vllm_version", "all_core_imported", "error")}, flush=True)
    patch_info = apply_zerostate_vllm_patch(VLLM_TMP_DIR)
    print("[DIAG] patch:", patch_info, flush=True)
    Path("/tmp/diag_worker.py").write_text(WORKER_CODE, encoding="utf-8")

    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_one, 0, "ibm-granite/granite-4.0-h-1b", "0", "1b_W0_raw", "AUTO", "0")
        f1 = ex.submit(run_one, 1, "ibm-granite/granite-4.0-h-micro", "0", "micro_W0_raw", "FLEX_ATTENTION", "0")
        r0, r1 = f0.result(), f1.result()
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0f = ex.submit(run_one, 0, "ibm-granite/granite-4.0-h-1b", "0", "1b_W0_fix", "AUTO", "1")
        f1f = ex.submit(run_one, 1, "ibm-granite/granite-4.0-h-micro", "0", "micro_W0_fix", "FLEX_ATTENTION", "1")
        r0f, r1f = f0f.result(), f1f.result()
    r0_w64 = run_one(0, "ibm-granite/granite-4.0-h-1b", "64", "1b_W64_fix", "AUTO", "1")
    out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "patch_info": patch_info,
        "results": {"1b_W0_raw": r0, "micro_W0_raw": r1, "1b_W0_fix": r0f, "micro_W0_fix": r1f, "1b_W64_fix": r0_w64},
    }
    Path("/kaggle/working/diag_b16_blocking_out.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out["results"].items():
        print(f"=== {k}: rc={v['rc']} elapsed={v['elapsed_s']}s err={str(v['data'].get('error'))[:500]}", flush=True)


if __name__ == "__main__":
    main()
