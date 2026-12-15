# Reproducing DMTP on Ascend

## Introduction

This branch ports [vLLM #71185](https://github.com/vllm-project/vllm/pull/71185) at `b5398a98fa` to Ascend MRV2. The plugin registers `dmtp` and both draft architectures. The target's last post-norm state and next token feed its native Qwen MTP. The causal T1 pass runs eagerly with managed KV. The DFlash2 block graph consumes eight rows per request, adds the projected MTP state at slot 1 and selects six proposals conditioned on T1.

## Supported features and scope

- Use unquantized BF16 text weights, seven proposals, greedy drafting, equal target and draft TP, and PP, DP, PCP and DCP of one. The target needs indexed safetensors with `mtp.*` weights. Keep the original checkpoint directories intact.
- The main experiment uses [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and [its linear-residual draft](https://huggingface.co/Piggy12/Qwen3.8-27B-DMTP). [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) and [its SiLU draft](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP) are a separate comparison.
- Prefix hashing includes the successor token. Keep prefix caching and async scheduling off for the main experiment. Validate them independently after establishing the baseline.
- This is an experimental port. NPU graph replay, multi-rank execution, accuracy and throughput still require hardware validation. Only the trunk uses ACL Graph. No vision or expert-parallel workloads are covered by this reproduction.

For the Qwen3.8 baseline use the [iter3634 revision](https://huggingface.co/Piggy12/Qwen3.8-27B-DMTP/tree/08b5b46dd6371caec248b784c269ea7786492ead) and [z-lab DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). The DMTP conditioner has rank 256 and no activation. The five 2048-token windows override the full-attention layer labels. The GSM8K settings below follow the vLLM PR. The model card's temperature-1 results use a different workload and sampling policy.

## Environment preparation

Use a matching Ascend development image with CANN and torch-npu configured. In a dedicated environment, install the vLLM commit pinned by this checkout. The DMTP code is included in the plugin. No cherry-pick into vLLM is needed. Retain the repository paths below or adjust them for your image.

```bash
cd /vllm-workspace/vllm-ascend
PIN=$(cat .github/vllm-main-verified.commit)
git -C ../vllm fetch origin "$PIN"
git -C ../vllm switch --detach "$PIN"
VLLM_TARGET_DEVICE=empty python -m pip install -e ../vllm --no-build-isolation --no-deps
python -m pip install -e . --no-build-isolation --no-deps
git rev-parse HEAD
git -C ../vllm rev-parse HEAD
python -c 'import torch_npu, vllm, vllm_ascend; print(vllm.__file__, vllm_ascend.__file__)'
```

## Deployment

Run each arm on the same idle device set. Use TP1 for the closest comparison if the weights and cache fit. For example, use TP2 on two 64 GB cards and report it separately. Keep TP and the request order fixed across arms. Set `ARM` to `target`, `dflash2`, or `dmtp`. Set `DRAFT` to the matching checkpoint for each speculative arm.

```bash
cd /workspace
export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_RT_VISIBLE_DEVICES=0,1
TP=2
TARGET=/data/nfs/model/Qwen3.8-27B
DRAFT=/data/nfs/model/Qwen3.8-27B-DMTP
ARM=dmtp
extra=()
case "$ARM" in
  target) ;;
  dflash2|dmtp)
    method=dflash
    if [[ "$ARM" == dmtp ]]; then method=dmtp; fi
    spec=$(python -c 'import json,sys; print(json.dumps(dict(method=sys.argv[1],model=sys.argv[2],num_speculative_tokens=7,draft_tensor_parallel_size=int(sys.argv[3]),draft_sample_method="greedy")))' "$method" "$DRAFT" "$TP")
    extra=(--speculative-config "$spec")
    ;;
  *) echo "Unknown arm" >&2; exit 1 ;;
esac
vllm serve "$TARGET" --language-model-only --served-model-name qwen \
  --port 8000 --dtype bfloat16 --tensor-parallel-size "$TP" \
  --max-model-len 3072 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --no-enable-prefix-caching --no-async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' "${extra[@]}"
```

## Functional verification

In a second shell, verify nonempty text and a nonzero draft count. To isolate failures, add `--enforce-eager` to the server and remove the compilation config. A dummy-load smoke test only checks plumbing. Measure acceptance with real weights.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What is 9 times 7?"}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
cd /vllm-workspace/vllm-ascend
python examples/dmtp_gsm8k.py --smoke --out results/smoke
```

## Accuracy evaluation and performance

Use an idle server for each arm. The script reads GSM8K test JSONL with `question` and `answer` fields or downloads the test split via the optional `datasets` package if `--data` is omitted. Run the matching command once per server. Use a fresh output directory for each run.

```bash
python examples/dmtp_gsm8k.py --data /data/gsm8k/test.jsonl --out results/dmtp
# After restarting with the matching DFlash2 checkpoint
python examples/dmtp_gsm8k.py --data /data/gsm8k/test.jsonl --out results/dflash2
# After restarting without speculation
python examples/dmtp_gsm8k.py --data /data/gsm8k/test.jsonl --out results/target --target-only
```

The client runs 200, 400 and 660 requests at concurrency 1, 8 and 32. It excludes a warmup batch per concurrency and differences server counters. Pooled acceptance length is one plus accepted draft tokens divided by proposal rounds. Each position uses all proposal rounds as its denominator. Compare throughput against the target-only run at the same concurrency.

The client uses the raw question, a 1024-token cap and last-number matching. It records responses, truncations and token counts in each JSON. The upstream post does not specify every prompt and scoring detail. Treat scores as a local comparison. The reported H20 figures are reference values only.
