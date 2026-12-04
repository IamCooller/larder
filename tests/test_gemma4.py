#!/usr/bin/env python3
"""Gemma 4 MoE (mlx_lm gemma4_text) on the streamed arena path, on a toy with no real weights:

    perl -e 'alarm shift; exec @ARGV' 280 python3 tests/test_gemma4.py

The toy is the 26B-A4B's layout at KB scale: model_type gemma4 around gemma4_text, sliding
and full attention layers (window 16), k_eq_v on the full ones, head dims 256 and 512, a
dense MLP beside 32 experts top 4 in every layer, 4-bit g64 with the router at 8 bits, bf16,
a word-level tokenizer and chat template. tools/stream_pack.py --from-dir packs it slim.
Stock's one call over 32 experts takes MLX's sorted-rhs kernel from 128 pairs (32 positions).

1. Model level, against stock mlx_lm on the same weights fed the same calls: passes of 40
   (sorted-rhs) and 24 positions (wide, per row; past the window), 12 decode steps, a
   36-position pass (sorted-rhs, arena warm) and a 2-position pass on the rotated caches, 8
   more steps. Every call's logits, the greedy ids and every cache array bit-equal, on a
   6-slot arena through the Python path and, where moe_native is built, the native agent,
   and in budget mode (--mem-peak-gb).
2. Engine level: StreamingLLM from the pack as server.py builds it (cache bias asked 0.5,
   reuse on, 32-position prefill passes): a second turn takes the first turn's whole cache up
   past the window, replies equal a stock engine's, and replaying the streamed engine's calls
   on stock mlx_lm gives its logits bit for bit.
3. Gates: the startup line says cache bias 0 and no CacheBiasedMoE is built; MTP and
   --defer-mode always are refused; chunkattn reads Gemma's head dims (scale 1) from head_dim;
   the slim pack's tokenizer stops on config.json's eos list.
4. The Metal prefill plan's attention term: prefill_fit is unchanged without it and with it
   the widest pass whose MoE rows and stock scores fit; chunkattn.scores_slope reads scores
   for a layer it leaves to stock and none for a chunked one; and a kept conversation's
   2,100-word prompt at --prefill-step 0 is cut into passes by the term (one pass without
   it), every call bit-equal to stock replayed.
"""
import atexit
import faulthandler
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Calibration caches and stored fronts land in a scratch home, not the user's.
_HOME = tempfile.mkdtemp(prefix="gemma4-toy-")
os.environ["HOME"] = _HOME
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import gemma4
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

import chunkattn
import moe_stream
import stream_fast

faulthandler.dump_traceback_later(270, exit=True)

V, W, LAYERS = 256, 16, 4
TEXT = dict(
    model_type="gemma4_text", hidden_size=128, num_hidden_layers=LAYERS, intermediate_size=64,
    num_attention_heads=2, head_dim=256, global_head_dim=512, num_key_value_heads=2,
    num_global_key_value_heads=1, num_kv_shared_layers=0, hidden_size_per_layer_input=0,
    vocab_size=V, vocab_size_per_layer_input=V, sliding_window=W,
    layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    attention_k_eq_v=True, enable_moe_block=True, num_experts=32, top_k_experts=4,
    moe_intermediate_size=64, use_double_wide_mlp=False, final_logit_softcapping=30.0,
    rms_norm_eps=1e-6, tie_word_embeddings=True, max_position_embeddings=4096,
    rope_parameters={
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}})
# The real config names its end-of-turn token only in eos_token_id, beside the tokenizer's own <eos>.
CFG = {"model_type": "gemma4", "vocab_size": V, "tie_word_embeddings": True, "text_config": TEXT,
       "eos_token_id": [3, 0]}
QUANT = {"group_size": 64, "bits": 4, "mode": "affine",
         **{f"language_model.model.layers.{i}.router.proj": {"group_size": 64, "bits": 8}
            for i in range(LAYERS)}}
RES = 6
WORDS = ["<pad>", "<unk>", "<start>", "<end>", "user", "assistant", "tool"]
WORDS += [f"w{i}" for i in range(V - len(WORDS))]
TEMPLATE = ("{% for m in messages %}<start> {{ m['role'] }} {{ m['content'] }} <end> {% endfor %}"
            "{% if add_generation_prompt %}<start> assistant {% endif %}")
rng = np.random.default_rng(3)
PROMPT = rng.integers(7, V, 64).tolist()
MORE = rng.integers(7, V, 38).tolist()


def build(src):
    """The toy checkpoint as mlx-community saves the real one: post-sanitize keys, quantized, one shard."""
    mx.random.seed(0)
    m = gemma4.Model(gemma4.ModelArgs.from_dict(CFG))
    # Norm gains, router scales and layer scalars away from 1, so every one of them is exercised.
    flat = tree_flatten(m.parameters())
    m.update(tree_unflatten([(k, 0.5 + mx.random.uniform(shape=v.shape)) for k, v in flat
                             if any(s in k for s in ("norm", "scale", "layer_scalar"))]))
    m.set_dtype(mx.bfloat16)
    pred = m.quant_predicate
    nn.quantize(m, group_size=64, bits=4,
                class_predicate=lambda p, mod: hasattr(mod, "to_quantized") and pred(p, mod))
    mx.eval(m.parameters())
    weights = dict(tree_flatten(m.parameters()))
    assert "language_model.model.layers.0.experts.switch_glu.gate_proj.scales" in weights
    src.mkdir(parents=True)
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model.safetensors" for k in weights}}))
    (src / "config.json").write_text(json.dumps({**CFG, "quantization": QUANT}))
    from tokenizers import Tokenizer, models, pre_tokenizers
    tk = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.add_special_tokens(["<start>", "<end>"])
    tk.save(str(src / "tokenizer.json"))
    (src / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "chat_template": TEMPLATE,
        "eos_token": "<end>", "unk_token": "<unk>", "pad_token": "<pad>"}))


def pack(src, out):
    r = subprocess.run([sys.executable, str(REPO / "tools" / "stream_pack.py"),
                        "--from-dir", str(src), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    kept = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any(".switch_glu." in k for k in kept), "experts left in the slim shard"
    index = json.loads((out / "experts_index.json").read_text())
    assert len(index) == 3 * LAYERS and all(".experts.switch_glu." in k for k in index), sorted(index)


def stock(src):
    model, _ = load_model(src)
    return model


def slim(out):
    model, tok, is_slim = stream_fast.load_slim_aware(out, str(out))
    assert is_slim, "the pack did not load as slim"
    assert tok.eos_token_ids == {3, 0}, f"eos {tok.eos_token_ids}: config.json's list not read"
    return model


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(a, b).item())


def cache_arrays(cache):
    return [a for c in cache for a in c.state if a is not None]


def drive(model):
    """The call plan of part 1: (logits of every call, greedy ids, cache arrays)."""
    cache, outs, ids = make_prompt_cache(model), [], []

    def call(toks):
        y = model(mx.array(toks)[None], cache=cache)
        mx.eval(y)
        outs.append(y)
        return int(mx.argmax(y[0, -1]).item())

    def decode(t, n):
        for _ in range(n):
            ids.append(t)
            t = call([t])
        return t

    call(PROMPT[:40])
    t = decode(call(PROMPT[40:]), 12)
    call(MORE[:36])
    t = decode(call(MORE[36:]), 8)
    ids.append(t)
    arrays = cache_arrays(cache)
    mx.eval(arrays)
    assert cache[0].offset > W and cache[0].offset == len(PROMPT) + 12 + len(MORE) + 8
    return outs, ids, arrays


def check_same(ref, got, what):
    (ro, ri, ra), (go, gi, ga) = ref, got
    assert len(ro) == len(go)
    for j, (a, b) in enumerate(zip(ro, go)):
        assert same(a, b), f"{what}: call {j} logits differ (max {float(mx.abs(a - b).max()):.3g})"
    assert ri == gi, f"{what}: greedy ids differ"
    assert len(ra) == len(ga) and all(same(a, b) for a, b in zip(ra, ga)), f"{what}: cache arrays differ"


def part1(src, out):
    ref = drive(stock(src))
    model = slim(out)
    stream_fast.install(model, out, resident=RES, native=False)
    glus = stream_fast.glus_of(model)
    assert len(glus) == LAYERS and stream_fast.top_k_of(model) == 4
    assert stream_fast.n_experts_of(model) == 32
    r0 = stream_fast.STATS["rows_read"]
    check_same(ref, drive(model), "python path")
    assert stream_fast.STATS["rows_read"] > r0
    print(f"  1. python path: {len(ref[0])} calls bit-equal to stock, "
          f"{stream_fast.STATS['rows_read'] - r0} expert rows read")
    if stream_fast.native_default() is None:
        print("  1. native agent: moe_native is not built for this Python, skipped")
    else:
        model = slim(out)
        stream_fast.install(model, out, resident=RES, native=True)
        park0 = stream_fast.TIMERS["native_park"]
        got = drive(model)
        stream_fast.native_sync()
        assert stream_fast._NATIVE is not None and not stream_fast._NATIVE.agent.error
        assert stream_fast.TIMERS["native_park"] > park0, "no native pass ran"
        check_same(ref, got, "native agent")
        print("  1. native agent: bit-equal to stock")
    # Budget mode (--mem-peak-gb): its shared store and its own kernel rule, no native agent.
    model = slim(out)
    stream_fast.install(model, out, resident=RES, native=False)
    stream_fast.enable_budget(model, mx.get_active_memory() / 1e9 + 1.0)
    check_same(ref, drive(model), "budget mode")
    print("  1. budget mode: bit-equal to stock")


class Recorder:
    """Every top-level model call, per model: its cache, input ids and logits."""

    def __init__(self):
        self.log, self.orig = {}, gemma4.Model.__call__
        orig = self.orig

        def call(model, inputs, cache=None, **kw):
            y = orig(model, inputs, cache=cache, **kw)
            mx.eval(y)
            self.log.setdefault(id(model), []).append((cache[0], np.array(inputs), y))
            return y
        gemma4.Model.__call__ = call

    def close(self):
        gemma4.Model.__call__ = self.orig


def turns(llm):
    """Two turns of a conversation the way a client sends them: (reply ids, cached tokens) each."""
    msgs = [{"role": "user", "content": " ".join(WORDS[t] for t in PROMPT[:44])}]
    out = []
    for _ in range(2):
        reply = "".join(llm.stream(messages=msgs, max_tokens=12))
        n = llm.stats()["tokens"]
        out.append((llm._seen[len(llm._seen) - n:], llm.stats()["cached_tokens"], len(llm._seen)))
        msgs = msgs + [{"role": "assistant", "content": reply},
                       {"role": "tool", "content": " ".join(WORDS[t] for t in MORE[:34])}]
    return out


def part2(src, out):
    rec = Recorder()
    try:
        llm = moe_stream.StreamingLLM(model=str(out), resident=RES, prefill_step=32)
        llm.reuse, llm.keep_convs = True, 2
        assert stream_fast.glus_of(llm.model) and not any(
            isinstance(stream_fast._moe_of(l), stream_fast.CacheBiasedMoE) for l in llm.model.layers)
        got = turns(llm)
        ref_llm = moe_stream.StreamingLLM.__new__(moe_stream.StreamingLLM)
        ref_llm.model, ref_llm.tokenizer = stock(src), llm.tokenizer
        ref_llm.max_tokens, ref_llm.prefill_step, ref_llm.resident = 12, 32, 0
        ref_llm.thinking, ref_llm.profile, ref_llm.model_path = False, None, str(src)
        ref_llm._setup_chat("slice")
        ref_llm.reuse, ref_llm.keep_convs = True, 2
        ref = turns(ref_llm)
    finally:
        rec.close()
    (r1, c1, n1), (r2, c2, n2) = got
    assert [r for r, _, _ in got] == [r for r, _, _ in ref], "replies differ from the stock engine"
    assert c1 == 0 and c2 == n1 > W, f"turn 2 took up {c2} of {n1} cached tokens (window {W})"
    # The streamed engine's calls replayed on stock mlx_lm, one fresh cache per cache it used.
    calls, base, caches = rec.log[id(llm.model)], stock(src), {}
    for j, (c0, ids, y) in enumerate(calls):
        cache = caches.setdefault(id(c0), make_prompt_cache(base))
        z = base(mx.array(ids), cache=cache)
        assert same(y, z), f"engine call {j} ({ids.shape[1]} ids) differs from stock"
    print(f"  2. engine: turn 2 took up all {c2} cached tokens past the {W}-position window; "
          f"{len(calls)} calls bit-equal to stock replayed, replies equal the stock engine's")


def part3(src, out):
    model = slim(out)
    got = chunkattn._attention_modules(model)[1]
    assert got == {(2, 2, 256), (2, 1, 512)}, f"chunkattn read Gemma's shapes as {got}"
    for kw, why in ((dict(mtp=True), "MTP"), (dict(defer=True), "--defer-mode always")):
        try:
            stream_fast.install(slim(out), out, resident=RES, native=False, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{why} was not refused")
    stream_fast.install(model, out, resident=RES, cache_bias=0.5, native=False)
    assert all(g._bias_hook is None for g in stream_fast.glus_of(model))
    assert not any(isinstance(stream_fast._moe_of(l), stream_fast.CacheBiasedMoE) for l in model.layers)
    print("  3. gates: cache bias 0, MTP and run-ahead refused, chunkattn reads head_dim where the scale is 1")


class _Kv:
    """A KV cache as the prefill planner reads one: its position count and no bytes."""
    nbytes = step = 0
    keys = values = None

    def __init__(self, offset):
        self.offset = offset


def part4(src, out):
    room0, A = stream_fast.prefill_room, 20.0
    stream_fast.prefill_room = lambda: 64e6
    rec = Recorder()
    try:
        # The term: the old fit without it, the widest pass whose MoE rows and stock scores fit with it.
        stream_fast.set_prefill_budget_gb(1.0, row_elems=4 * 128, fixed=1e6)
        fixed, rate = stream_fast.prefill_need()
        caches = [_Kv(300)]
        stream_fast.set_prefill_scores(None)
        assert stream_fast.prefill_fit(caches) == int((64e6 - fixed) / rate)
        stream_fast.set_prefill_scores((A, 0.0, 0.0))
        n = stream_fast.prefill_fit(caches)
        need = lambda m: fixed + rate * m + A * m * (300 + m)
        assert 0 < n and need(n) <= 64e6 < need(n + 1), n
        # chunkattn's side: a layer it leaves to stock holds scores, a chunked one none.
        model, kept = slim(out), chunkattn.layout
        try:
            chunkattn.layout = {}
            s = chunkattn.scores_slope(model)
            assert s and s[0] > 0, s
            chunkattn.layout = {d: (0.0, 16) for d in map(chunkattn._dims, model.modules()) if d}
            assert chunkattn.scores_slope(model) is None
        finally:
            chunkattn.layout = kept
        # The engine: a kept conversation's long prompt at --prefill-step 0 goes through the plan, cut where the scores do not fit.
        long = " ".join(WORDS[7 + i % (V - 7)] for i in range(2100))
        llms, pieces = [], []
        for slope in (None, (A, 0.0, 0.0)):
            llm = moe_stream.StreamingLLM(model=str(out), resident=RES, prefill_step=0)
            llm.reuse = True
            stream_fast.set_prefill_scores(slope)
            "".join(llm.stream(messages=[{"role": "user", "content": long}], max_tokens=4))
            llms.append(llm)
            pieces.append(llm.stats()["prefill_pieces"])
    finally:
        rec.close()
        stream_fast.prefill_room = room0
        stream_fast.set_prefill_scores(None)
    assert pieces[0] == [] and len(pieces[1]) >= 2, pieces
    base = stock(src)
    for llm in llms:
        caches = {}
        for j, (c0, ids, y) in enumerate(rec.log[id(llm.model)]):
            z = base(mx.array(ids), cache=caches.setdefault(id(c0), make_prompt_cache(base)))
            assert same(y, z), f"planned call {j} ({ids.shape[1]} ids) differs from stock"
    print(f"  4. plan: stock scores cut a {sum(pieces[1])}-id prompt into passes {pieces[1]} "
          f"(one pass without them); every call bit-equal to stock replayed")


def main():
    if stream_fast.BACKEND != "metal":
        print(f"test_gemma4: skipped (Gemma 4 streams on Metal only, this is {stream_fast.BACKEND})")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "pack"
        build(src)
        pack(src, out)
        part1(src, out)
        part2(src, out)
        part3(src, out)
        part4(src, out)
    print("test_gemma4: all passed")


if __name__ == "__main__":
    main()
