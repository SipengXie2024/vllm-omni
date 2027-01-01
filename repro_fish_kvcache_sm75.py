import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE_SHA = "3697976d0677e751ba67acae49dad2e0bb191d4c"
HEAD_SHA = "23fb38e41112b58293db9cb315db9f43a23b7418"
FORK_URL = "https://github.com/SipengXie2024/vllm-omni.git"
OUT_DIR = Path("/content/fish_pr_evidence")

WORKER_CODE = """
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
import triton
import vllm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile
from vllm.utils.mem_utils import get_max_shared_memory_bytes

repo_dir = Path(sys.argv[1])
out_json = Path(sys.argv[2])
label = sys.argv[3]
sys.path.insert(0, str(repo_dir))

from vllm_omni.attention import fish_kvcache_attn, fish_kvcache_triton


def reference_decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale):
    block_size = int(k_cache.shape[1])
    num_q_heads = int(q.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    outputs = []
    for batch_idx in range(q.shape[0]):
        seq_len = int(seq_lens[batch_idx].item())
        if seq_len <= 0:
            outputs.append(torch.zeros_like(q[batch_idx], dtype=torch.float32))
            continue
        k_rows = []
        v_rows = []
        for logical_block in range((seq_len + block_size - 1) // block_size):
            physical_block = int(block_table[batch_idx, logical_block].item())
            start = logical_block * block_size
            take = min(block_size, seq_len - start)
            k_rows.append(k_cache[physical_block, :take])
            v_rows.append(v_cache[physical_block, :take])
        k = torch.cat(k_rows, dim=0).to(torch.float32)
        v = torch.cat(v_rows, dim=0).to(torch.float32)
        per_head = []
        for q_head in range(num_q_heads):
            kv_head = q_head // (num_q_heads // num_kv_heads)
            scores = torch.matmul(k[:, kv_head, :], q[batch_idx, q_head].to(torch.float32)) * scale
            weights = torch.softmax(scores, dim=0)
            per_head.append(torch.matmul(weights, v[:, kv_head, :]))
        outputs.append(torch.stack(per_head, dim=0))
    return torch.stack(outputs, dim=0).to(q.dtype)


def count_cache(cache_dir: Path):
    files = [p for p in cache_dir.rglob("*") if p.is_file()]
    cubins = [p for p in files if p.suffix == ".cubin"]
    fish_cubins = [
        p for p in cubins
        if any(k in p.name for k in ("_small_decode_kernel", "_split_partial_decode_kernel", "_split_combine_decode_kernel"))
    ]
    return {
        "total_files": len(files),
        "cubins": len(cubins),
        "fish_cubins": len(fish_cubins),
    }


def make_inputs(batch_size: int, max_seq_len: int, block_table_cols: int, dtype=torch.float16):
    torch.manual_seed(42 + batch_size * 10000 + max_seq_len)
    device = torch.device("cuda:0")
    num_q_heads = 32
    num_kv_heads = 8
    head_dim = 128
    block_size = 16
    needed_blocks = (max_seq_len + block_size - 1) // block_size
    num_blocks = max(batch_size * needed_blocks + 8, block_table_cols + 8)
    q = torch.randn((batch_size, num_q_heads, head_dim), device=device, dtype=dtype)
    packed_kv = torch.randn((num_blocks, num_kv_heads, block_size, 2 * head_dim), device=device, dtype=dtype)
    k_cache, v_cache = packed_kv.transpose(1, 2).split(head_dim, dim=-1)
    block_table = torch.zeros((batch_size, block_table_cols), device=device, dtype=torch.int32)
    for b in range(batch_size):
        block_table[b, :needed_blocks] = torch.arange(
            b * needed_blocks, (b + 1) * needed_blocks, device=device, dtype=torch.int32
        ) % num_blocks
    seq_lens = torch.full((batch_size,), max_seq_len, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    return q, k_cache, v_cache, block_table, seq_lens, out


cache_dir = Path(tempfile.mkdtemp(prefix="fish_triton_cache_"))
os.environ["TRITON_CACHE_DIR"] = str(cache_dir)

partial_fn = fish_kvcache_triton._split_partial_decode_kernel
small_fn = fish_kvcache_triton._small_decode_kernel
if hasattr(fish_kvcache_triton, "_long_decode_launch_config"):
    selected_block_n, selected_stages = fish_kvcache_triton._long_decode_launch_config(torch.device("cuda:0"))
else:
    selected_block_n, selected_stages = 128, 3

partial_sig = {
    "Q": "*fp16",
    "K": "*fp16",
    "V": "*fp16",
    "BLOCK_TABLE": "*i32",
    "SEQ_LENS": "*i32",
    "PARTIAL_M": "*fp32",
    "PARTIAL_L": "*fp32",
    "PARTIAL_ACC": "*fp32",
}
partial_constexprs = {
    "SCALE": 128**-0.5,
    "NUM_Q_HEADS": 32,
    "NUM_KV_HEADS": 8,
    "KV_GROUP": 4,
    "BLOCK_H": 4,
    "BLOCK_D": 128,
    "BLOCK_N": selected_block_n,
    "K_STRIDE_BLOCK": 32768,
    "K_STRIDE_TOKEN": 256,
    "K_STRIDE_HEAD": 4096,
    "K_STRIDE_DIM": 1,
    "V_STRIDE_BLOCK": 32768,
    "V_STRIDE_TOKEN": 256,
    "V_STRIDE_HEAD": 4096,
    "V_STRIDE_DIM": 1,
    "SPLIT_TOKENS": 1024,
    "MIN_SEQ_LEN": 1025,
}
for name, val in (("MAX_BLOCKS_PER_SEQ", 128), ("BATCH_SIZE", 1)):
    idx = partial_fn.arg_names.index(name)
    if idx in partial_fn.constexprs:
        partial_constexprs[name] = val
    else:
        partial_sig[name] = "i32"

probe_cache = Path(tempfile.mkdtemp(prefix="fish_probe_cache_"))
os.environ["TRITON_CACHE_DIR"] = str(probe_cache)
compiled_partial = triton_compile(
    ASTSource(fn=partial_fn, signature=partial_sig, constexprs=partial_constexprs),
    target=GPUTarget("cuda", 75, 32),
    options={"num_warps": 4, "num_stages": selected_stages},
)
partial_shared_bytes = int(compiled_partial.metadata.shared)
shutil.rmtree(probe_cache, ignore_errors=True)
os.environ["TRITON_CACHE_DIR"] = str(cache_dir)

scale = 128**-0.5
q0, k0, v0, bt0, sl0, out0 = make_inputs(1, 64, 64)
fish_kvcache_attn.fish_decode_kvcache_attn(q0, k0, v0, bt0, sl0, out0, scale=scale, max_seq_len=64)
torch.cuda.synchronize()
warm_cache = count_cache(cache_dir)

warm_baseline_s = []
for _ in range(5):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fish_kvcache_attn.fish_decode_kvcache_attn(q0, k0, v0, bt0, sl0, out0, scale=scale, max_seq_len=64)
    torch.cuda.synchronize()
    warm_baseline_s.append(round(time.perf_counter() - t0, 6))

schedule = [
    (1, 128, 64),
    (1, 256, 64),
    (1, 512, 64),
    (1, 1024, 64),
    (1, 128, 80),
    (1, 256, 96),
    (1, 512, 112),
    (1, 1024, 128),
    (1, 1025, 128),
    (1, 2049, 192),
    (1, 3073, 256),
    (1, 4097, 320),
    (2, 1025, 128),
    (2, 2049, 192),
    (3, 2049, 192),
    (4, 3073, 256),
]

outer_trials = []
for bsz, msl, cols in schedule:
    q, k_c, v_c, bt, sl, out = make_inputs(bsz, msl, cols)
    before = count_cache(cache_dir)
    err = None
    repeat_s = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        fish_kvcache_attn.fish_decode_kvcache_attn(q, k_c, v_c, bt, sl, out, scale=scale, max_seq_len=msl)
        torch.cuda.synchronize()
        first_s = round(time.perf_counter() - t0, 6)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        fish_kvcache_attn.fish_decode_kvcache_attn(q, k_c, v_c, bt, sl, out, scale=scale, max_seq_len=msl)
        torch.cuda.synchronize()
        repeat_s = round(time.perf_counter() - t1, 6)
    except Exception as exc:
        torch.cuda.synchronize()
        first_s = round(time.perf_counter() - t0, 6)
        err = f"{type(exc).__name__}: {exc}"
    after = count_cache(cache_dir)
    outer_trials.append({
        "batch_size": bsz,
        "max_seq_len": msl,
        "block_table_cols": cols,
        "first_s": first_s,
        "repeat_warm_s": repeat_s,
        "delta_fish_cubins": after["fish_cubins"] - before["fish_cubins"],
        "delta_files": after["total_files"] - before["total_files"],
        "error": err,
    })

direct_step_trials = []
for msl in range(65, 73):
    q, k_c, v_c, bt, sl, out = make_inputs(1, msl, 64)
    before = count_cache(cache_dir)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fish_kvcache_attn.fish_decode_kvcache_attn(q, k_c, v_c, bt, sl, out, scale=scale, max_seq_len=msl)
    torch.cuda.synchronize()
    first_s = round(time.perf_counter() - t0, 6)
    after = count_cache(cache_dir)
    direct_step_trials.append({
        "max_seq_len": msl,
        "first_s": first_s,
        "delta_fish_cubins": after["fish_cubins"] - before["fish_cubins"],
        "delta_files": after["total_files"] - before["total_files"],
    })

final_cache = count_cache(cache_dir)

parity_cases = []
for dtype_name, dt in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
    for bsz, msl in ((1, 137), (1, 1025), (2, 1540), (3, 2300)):
        cols = ((msl + 15) // 16 + 15) // 16 * 16
        q, k_c, v_c, bt, sl, out = make_inputs(bsz, msl, cols, dtype=dt)
        err = None
        max_abs = None
        close_ok = False
        try:
            fish_kvcache_attn.fish_decode_kvcache_attn(q, k_c, v_c, bt, sl, out, scale=scale, max_seq_len=msl)
            torch.cuda.synchronize()
            ref = reference_decode_attention(q, k_c, v_c, bt, sl, scale)
            max_abs = round(float((out.float() - ref.float()).abs().max().item()), 6)
            torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
            close_ok = True
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        parity_cases.append({
            "dtype": dtype_name,
            "batch_size": bsz,
            "max_seq_len": msl,
            "max_abs_diff": max_abs,
            "assert_close_3e2": close_ok,
            "error": err,
        })

props = torch.cuda.get_device_properties(0)
result = {
    "label": label,
    "git_sha": os.popen(f"git -C {repo_dir} rev-parse HEAD").read().strip(),
    "environment": {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "max_shared_memory_bytes_vllm": int(get_max_shared_memory_bytes(0)),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "vllm_version": vllm.__version__,
    },
    "selected_long_decode_config": {
        "BLOCK_N": selected_block_n,
        "num_stages": selected_stages,
        "compiled_sm75_shared_bytes": partial_shared_bytes,
    },
    "warm_baseline_s": warm_baseline_s,
    "warm_cache": warm_cache,
    "outer_backend_schedule_trials": outer_trials,
    "direct_per_step_max_seq_len_trials": direct_step_trials,
    "final_cache": final_cache,
    "numerical_parity": parity_cases,
}
out_json.write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
shutil.rmtree(cache_dir, ignore_errors=True)
"""


def run(cmd, cwd=None, check=True):
    print("RUN:", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check)


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "vllm==0.36.0", "pytest", "pytest-asyncio", "pytest-mock", "pytest-timeout", "omegaconf", "prettytable", "aenum"],
        check=True,
    )

    work = Path(tempfile.mkdtemp(prefix="vllm_omni_repro_"))
    repo = work / "vllm-omni"
    run(["git", "clone", "--filter=blob:none", "--no-checkout", FORK_URL, str(repo)])
    run(["git", "fetch", "origin", "main", "bugfix/fish-kvcache-triton-sm75-despecialize"], cwd=repo)

    worker_file = work / "worker_eval.py"
    worker_file.write_text(WORKER_CODE, encoding="utf-8")

    diff_proc = run(["git", "diff", f"{BASE_SHA}...{HEAD_SHA}"], cwd=repo)
    diff_sha256 = hashlib.sha256(diff_proc.stdout.encode("utf-8")).hexdigest()

    for tag, sha in (("base", BASE_SHA), ("head", HEAD_SHA)):
        run(["git", "checkout", "--force", sha], cwd=repo)
        actual_sha = run(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()
        assert actual_sha == sha, f"Expected {sha}, got {actual_sha}"

        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo)
        pt = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", "-o", "addopts=", "--tb=short", "tests/attention/test_fish_kvcache_attn.py"],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
        )
        (OUT_DIR / f"pytest_{tag}_t4.txt").write_text(
            f"$ git rev-parse HEAD\n{actual_sha}\n$ pytest -v -o addopts= --tb=short tests/attention/test_fish_kvcache_attn.py\n\n"
            + pt.stdout
            + ("\n--- STDERR ---\n" + pt.stderr if pt.stderr else "")
            + f"\n[exit_code={pt.returncode}]\n",
            encoding="utf-8",
        )
        print(f"PYTEST {tag} ({sha[:7]}) rc={pt.returncode}", flush=True)

        w = subprocess.run(
            [sys.executable, str(worker_file), str(repo), str(OUT_DIR / f"{tag}_eval.json"), f"{tag}_{sha[:12]}"],
            cwd=work,
            text=True,
            capture_output=True,
        )
        if w.returncode != 0:
            print(f"EVAL {tag} FAILED rc={w.returncode}\nSTDOUT:\n{w.stdout}\nSTDERR:\n{w.stderr}", flush=True)
            raise SystemExit(w.returncode)
        print(f"EVAL {tag} done", w.stdout[-200:], flush=True)

    base_data = json.loads((OUT_DIR / "base_eval.json").read_text(encoding="utf-8"))
    head_data = json.loads((OUT_DIR / "head_eval.json").read_text(encoding="utf-8"))
    combined = {
        "base_sha": BASE_SHA,
        "head_sha": HEAD_SHA,
        "diff_sha256": diff_sha256,
        "base": base_data,
        "head": head_data,
    }
    (OUT_DIR / "t4_sm75_ab_results.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(Path(__file__), OUT_DIR / "repro_fish_kvcache_sm75.py")
    shutil.make_archive("/content/fish_pr_evidence", "tar", root_dir=OUT_DIR)
    print("ALL_T4_EVIDENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
