import os, subprocess, sys, torch

print("=== GPU ===")
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv"]).decode().strip())
print(f"python: {sys.version.split()[0]} | torch: {torch.__version__} | cuda: {torch.version.cuda} | cap: {torch.cuda.get_device_capability(0)}")
for pkg in ("triton", "transformers", "fla", "causal_conv1d", "flash_attn", "accelerate", "datasets", "scipy", "einops"):
    try:
        m = __import__(pkg)
        print(f"  HAS {pkg}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"  NO  {pkg}: {type(e).__name__}: {e}")
print("=== DISK ===")
print(subprocess.check_output(["df", "-h", "/content", "/root"]).decode().strip())
hf = os.path.expanduser("~/.cache/huggingface/hub")
print("=== HF CACHE ===", os.listdir(hf) if os.path.isdir(hf) else "none")
os.makedirs("/content/radixdelta", exist_ok=True)
print("[PROBE OK]")
