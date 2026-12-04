#!/usr/bin/env python3
"""Inkling 2 Mini (the vendored mlx-lm PR model, inkling2_vendor/) on the streamed arena path, on a toy with no real weights:

    perl -e 'alarm shift; exec @ARGV' 280 python3 tests/test_inkling2.py

The toy is the Mini's layout at KB scale: model_type inkling2_loop, 8 layers whose layers 2-5 run three passes a token
(the looped core, with its message gates), sliding layers (window 16) and full ones with their dynamic short convolutions,
relative-position logits, sinks and softcaps, 32 experts top 4 with gate and up fused in one projection whose rows
alternate, nvfp4 experts with a global scale an expert in layers 0-4 and mxfp8 ones in 5-7, the dense part affine 4-bit
g64, bf16 with the routers and depth queries in f32, two shards with layer 3's experts across them. tools/stream_pack.py
packs it slim (gate and up apart). Stock's one call over 32 experts takes MLX's sorted-rhs kernel from 128 pairs.

0. Thinking off renders reasoning_effort "none" for a template whose only switch it is (Inkling 2's thinks when it is
   absent), and a template with enable_thinking (Qwen, Gemma 4, Flash-Next) or neither renders as before; install()
   refuses Inkling 2 with one line where gather_qmm has no global scale. Runs on any MLX.
1. Model level, against the vendored stock model on the same weights fed the same calls: passes of 40 (sorted-rhs) and
   24 positions (wide, per row; past the window), 12 decode steps, a 36-position pass and a 2-position pass on the
   rotated caches, 8 more steps. Every call's logits, the greedy ids and every cache array bit-equal, on a 6-slot arena
   through the Python path, the native agent where moe_native is built, and budget mode (--mem-peak-gb).
2. Engine level: StreamingLLM from the pack as server.py builds it (cache bias asked 0.5, 32-position prefill passes),
   two turns; replies equal a stock engine's, and replaying the streamed engine's calls on the stock model gives its
   logits bit for bit.
3. Gates: the startup line says cache bias 0 and no CacheBiasedMoE is built; MTP and --defer-mode always are refused;
   chunkattn takes no Inkling attention.

Needs MLX's gather_qmm with a global scale (MLX 0.32.3): on an older MLX it skips with one line.
"""
import atexit
import faulthandler
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Calibration caches and stored fronts land in a scratch home, not the user's.
_HOME = tempfile.mkdtemp(prefix="inkling2-toy-")
os.environ["HOME"] = _HOME
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.cache import make_prompt_cache

import chunkattn
import moe_stream
import stream_fast
from mlx_lm.models import inkling2          # served from inkling2_vendor/ by engine_log's finder
from mlx_lm.models.inkling2 import base as inkling2_base

faulthandler.dump_traceback_later(270, exit=True)

V, W, LAYERS, E, K = 256, 16, 8, 32, 4
TEXT = dict(
    hidden_size=128, num_hidden_layers=LAYERS, vocab_size=V, unpadded_vocab_size=V - 6,
    num_attention_heads=4, num_key_value_heads=2, head_dim=64,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=64,
    sliding_window_size=W, local_layer_ids=[0, 1, 2, 4, 6], d_rel=16, rel_extent=32,
    log_scaling_n_floor=8, log_scaling_alpha=0.1, rms_norm_eps=1e-6,
    qk_l2_clip_threshold=22.627416997969522, rel_l2_clip_threshold=8.0, sconv_kernel_size=4,
    n_layers_per_attn_res_block=2, n_routed_experts=E, num_experts_per_tok=K, intermediate_size=64,
    mlp_gate_softcap=4.0, mlp_up_softcap=25.0, route_scale=8.0, final_logit_softcapping=30.0,
    loop_config={"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8, "is_varloop": False})
CORE = range(2, 6)
NVFP4 = range(0, 5)          # the other layers' experts are mxfp8, as the Mini's last four
CFG = {"model_type": "inkling2_loop", "text_config": TEXT, "eos_token_id": 3,
       "vision_config": {"model_type": "inkling2_vision", "hidden_size": 64}}
QUANT = {"group_size": 64, "bits": 4, "mode": "affine"}
RES = 6
WORDS = ["<pad>", "<unk>", "<start>", "<end>", "user", "assistant", "tool"]
WORDS += [f"w{i}" for i in range(V - len(WORDS))]
TEMPLATE = ("{% for m in messages %}<start> {{ m['role'] }} {{ m['content'] }} <end> {% endfor %}"
            "{% if add_generation_prompt %}<start> assistant {% endif %}")
rng = np.random.default_rng(3)
PROMPT = rng.integers(7, V - 6, 64).tolist()
MORE = rng.integers(7, V - 6, 38).tolist()


def build(src):
    """The toy checkpoint as mlx-community saves the real one: post-sanitize keys, quantized, two shards."""
    mx.random.seed(0)
    m = inkling2.Model(inkling2.ModelArgs.from_dict(CFG))
    assert m.args.vision is None and len(m.model.language_model.layer_visits) == 2 + 4 * 3 + 2
    # Every parameter the init leaves at zero or one gets random values, so routers, depth queries, relative logits,
    # static conv weights and clip scales all take part.
    flat = tree_flatten(m.parameters())
    new = []
    for k, v in flat:
        if "norm" in k or k.endswith("_clip.scale"):
            new.append((k, 0.5 + mx.random.uniform(shape=v.shape)))
        elif not mx.any(v).item():
            new.append((k, 0.5 * mx.random.normal(v.shape)))
    m.update(tree_unflatten(new))
    cast = m.cast_predicate
    m.update(tree_unflatten([(k, v.astype(mx.bfloat16)) for k, v in tree_flatten(m.parameters()) if cast(k)]))
    pred = m.quant_predicate

    def quant(p, mod):
        if not hasattr(mod, "to_quantized"):
            return False
        e = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.", p)
        if e:
            return ({"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True} if int(e[1]) in NVFP4
                    else {"group_size": 32, "bits": 8, "mode": "mxfp8"})
        return pred(p, mod)
    nn.quantize(m, group_size=64, bits=4, class_predicate=quant)
    mx.eval(m.parameters())
    weights = dict(tree_flatten(m.parameters()))
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj.global_scale" in weights
    assert weights["model.language_model.layers.7.mlp.experts.down_proj.scales"].dtype == mx.uint8
    src.mkdir(parents=True)
    second = lambda k: (re.search(r"\.layers\.([4-9])\.", k) or ".layers.3.mlp.experts.down_proj." in k
                        or k.startswith(("model.language_model.norm", "model.language_model.final_input")))
    shards = {"model-00001-of-00002.safetensors": {k: v for k, v in weights.items() if not second(k)},
              "model-00002-of-00002.safetensors": {k: v for k, v in weights.items() if second(k)}}
    for name, part in shards.items():
        mx.save_safetensors(str(src / name), part)
    (src / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: n for n, part in shards.items() for k in part}}))
    (src / "config.json").write_text(json.dumps({**CFG, "quantization": QUANT, "quantization_config": QUANT}))
    write_tokenizer(src)


def write_tokenizer(d, specials=(), template=TEMPLATE, extra=None):
    from tokenizers import Tokenizer, models, pre_tokenizers
    d.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.add_special_tokens(["<start>", "<end>", *specials])
    tk.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "chat_template": template,
        "eos_token": "<end>", "unk_token": "<unk>", "pad_token": "<pad>", **(extra or {})}))


# Inkling 2's switch: no enable_thinking, and an absent reasoning_effort means thinking at 0.9.
EFFORT_TPL = ("{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none "
              "else 0.9 -%}effort={{ eff }}{% for m in messages %} {{ m['content'] }}{% endfor %}")
# Flash-Next's kind: both switches.
BOTH_TPL = ("{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}think="
            "{{ enable_thinking is defined and enable_thinking }} effort={{ eff }}{% for m in messages %} "
            "{{ m['content'] }}{% endfor %}")


def part0(tmp):
    """Thinking off renders reasoning_effort "none" for a template whose only switch it is; a template with
    enable_thinking (Qwen, Gemma 4, Flash-Next) or neither renders exactly as before."""
    from mlx_lm.utils import load_tokenizer
    write_tokenizer(tmp / "tok")
    tw = load_tokenizer(tmp / "tok")
    llm = moe_stream.StreamingLLM.__new__(moe_stream.StreamingLLM)
    llm.tokenizer, llm._tools = tw, None
    msgs = [{"role": "user", "content": "w1 w2"}]

    def render(tpl, on):
        tw._tokenizer.chat_template = tpl
        llm.set_thinking(on)
        return llm._raw_render(msgs)

    def before(tpl):
        tw._tokenizer.chat_template = tpl
        return tw.apply_chat_template(msgs, enable_thinking=False, add_generation_prompt=True, tokenize=False)
    assert render(EFFORT_TPL, False) == "effort=none w1 w2", render(EFFORT_TPL, False)
    assert render(EFFORT_TPL, True) == "effort=0.9 w1 w2"
    assert render(EFFORT_TPL, "high") == "effort=high w1 w2"
    for tpl in (BOTH_TPL, TEMPLATE):
        assert render(tpl, False) == before(tpl), (render(tpl, False), before(tpl))
    print("  0. thinking off: reasoning_effort none where it is the only switch, other templates as before")


def pack(src, out):
    r = subprocess.run([sys.executable, str(REPO / "tools" / "stream_pack.py"),
                        "--from-dir", str(src), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    kept = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert not any(".mlp.experts." in k for k in kept), "experts left in the slim shards"
    index = json.loads((out / "experts_index.json").read_text())
    want = {f"model.layers.{i}.mlp.experts.{p}" for i in range(LAYERS) for p in ("gate_proj", "up_proj", "down_proj")}
    assert set(index) == want, sorted(index)
    parts = [p["name"] for p in index["model.layers.0.mlp.experts.gate_proj"]["parts"]]
    assert parts == ["weight", "scales", "global_scale"], parts
    parts = [p["name"] for p in index["model.layers.7.mlp.experts.up_proj"]["parts"]]
    assert parts == ["weight", "scales"], parts
    # Gate and up records against the fused tensor's even and odd rows, byte for byte.
    w = mx.load(str(src / "model-00001-of-00002.safetensors"))["model.language_model.layers.1.mlp.experts.gate_up_proj.weight"]
    w = np.array(w)
    with open(out / "experts.bin", "rb") as f:
        for name, rows in (("gate_proj", w[:, 0::2]), ("up_proj", w[:, 1::2])):
            ent = index[f"model.layers.1.mlp.experts.{name}"]
            for e in (0, E - 1):
                f.seek(ent["offset"] + e * ent["stride"])
                got = np.frombuffer(f.read(ent["parts"][0]["bytes"]), dtype=np.uint32).reshape(rows.shape[1:])
                assert np.array_equal(got, rows[e]), f"layer 1 {name} expert {e}: record differs from the fused rows"
    q = json.loads((out / "config.json").read_text())["quantization"]
    assert q["model.language_model.layers.0.mlp.experts.gate_up_proj"]["mode"] == "nvfp4"
    assert q["model.language_model.layers.6.mlp.experts.down_proj"]["mode"] == "mxfp8"


def stock(src):
    model, _ = inkling2_base.load_model(src)
    return model


def slim(out):
    model, tok, is_slim = stream_fast.load_slim_aware(out, str(out))
    assert is_slim, "the pack did not load as slim"
    return model


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(a, b).item())


def cache_arrays(cache):
    out = []

    def walk(s):
        if isinstance(s, mx.array):
            out.append(s)
        elif isinstance(s, (list, tuple)):
            for x in s:
                walk(x)
    for c in cache:
        walk(c.state)
    return out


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
    assert len(cache) == 2 + 4 * 3 + 2, "one cache a layer visit"
    n = len(PROMPT) + 12 + len(MORE) + 8
    assert cache[0][0].offset == n > W and cache[3][0].offset == n
    return outs, ids, arrays


def check_same(ref, got, what):
    (ro, ri, ra), (go, gi, ga) = ref, got
    assert len(ro) == len(go)
    for j, (a, b) in enumerate(zip(ro, go)):
        assert same(a, b), f"{what}: call {j} logits differ (max {float(mx.abs(a - b).max()):.3g})"
    assert ri == gi, f"{what}: greedy ids differ"
    assert len(ra) == len(ga), f"{what}: {len(ra)} cache arrays against {len(ga)}"
    for j, (a, b) in enumerate(zip(ra, ga)):
        assert same(a, b), f"{what}: cache array {j} differs"


def part1(src, out):
    ref = drive(stock(src))
    model = slim(out)
    stream_fast.install(model, out, resident=RES, native=False)
    glus = stream_fast.glus_of(model)
    assert len(glus) == LAYERS and stream_fast.top_k_of(model) == K
    assert stream_fast.n_experts_of(model) == E
    # Its sliding caches sit inside CacheLists, which the window check must see through.
    assert moe_stream._windowed(model.make_cache())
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
    # Budget mode (--mem-peak-gb): its shared stores (one a record shape) and its own kernel rule, no native agent.
    model = slim(out)
    stream_fast.install(model, out, resident=RES, native=False)
    stream_fast.enable_budget(model, mx.get_active_memory() / 1e9 + 1.0)
    check_same(ref, drive(model), "budget mode")
    print("  1. budget mode: bit-equal to stock")


class Recorder:
    """Every top-level model call, per model: its first cache, input ids and logits."""

    def __init__(self):
        self.log, self.orig = {}, inkling2.Model.__call__
        orig = self.orig

        def call(model, inputs, cache=None, **kw):
            y = orig(model, inputs, cache=cache, **kw)
            mx.eval(y)
            self.log.setdefault(id(model), []).append((cache[0], np.array(inputs), y))
            return y
        inkling2.Model.__call__ = call

    def close(self):
        inkling2.Model.__call__ = self.orig


def turns(llm):
    """Two turns of a conversation the way a client sends them: the reply ids of each."""
    msgs = [{"role": "user", "content": " ".join(WORDS[t] for t in PROMPT[:44])}]
    out = []
    for _ in range(2):
        reply = "".join(llm.stream(messages=msgs, max_tokens=12))
        n = llm.stats()["tokens"]
        out.append(llm._seen[len(llm._seen) - n:])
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
        # The prefill plan's line, measured at load on two real passes, in place of the read-ahead sets and the prior.
        assert stream_fast._PF_SCORES is None and stream_fast._PREFILL_RATE > 0, stream_fast._PREFILL_RATE
        assert stream_fast.prefill_need() == (stream_fast._PREFILL_FIXED, stream_fast._PREFILL_RATE)
        rec.log.pop(id(llm.model), None)        # the measure's own passes, not turns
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
    assert got == ref, "replies differ from the stock engine"
    # The streamed engine's calls replayed on the stock model, one fresh cache per cache it used.
    calls, base, caches = rec.log[id(llm.model)], stock(src), {}
    for j, (c0, ids, y) in enumerate(calls):
        cache = caches.setdefault(id(c0), make_prompt_cache(base))
        z = base(mx.array(ids), cache=cache)
        assert same(y, z), f"engine call {j} ({ids.shape[1]} ids) differs from stock"
    print(f"  2. engine: two turns equal the stock engine's; {len(calls)} calls bit-equal to stock replayed")


def part3(src, out):
    model = slim(out)
    mods, shapes, _ = chunkattn._attention_modules(model)
    assert not shapes, f"chunkattn took an Inkling attention shape {shapes}"
    for kw, why in ((dict(mtp=True), "MTP"), (dict(defer=True), "--defer-mode always")):
        try:
            stream_fast.install(slim(out), out, resident=RES, native=False, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{why} was not refused")
    stream_fast.install(model, out, resident=RES, cache_bias=0.5, native=False)
    assert all(g._bias_hook is None for g in stream_fast.glus_of(model))
    assert not any(isinstance(stream_fast._moe_of(l), stream_fast.CacheBiasedMoE) for l in model.layers)
    assert all(l.mlp.experts is l.mlp.switch_mlp for l in model.layers)
    print("  3. gates: cache bias 0, MTP and run-ahead refused, chunkattn steps aside")


# Inkling 2's reply format as its tokenizer_config.json names it (`response_template`, mlx-community/Inkling-2-Mini-4bit at
# 9c0e2960), and the special tokens its template and replies use.
RESPONSE = {
    "defaults": {"role": "assistant"},
    "fields": {
        "content": {"close": "<|end_message|>", "content": "text", "content_args": {"strip": False}, "join": "",
                    "open_pattern": r"(?:<\|message_model\|>[^<]*)?<\|content_(?:text|tool_error|invoke_tool_text)\|>",
                    "repeats": True},
        "reasoning_content": {"close": "<|end_message|>", "content": "text", "content_args": {"strip": False},
                              "join": "", "open_pattern": r"(?:<\|message_model\|>[^<]*)?<\|content_thinking\|>",
                              "repeats": True},
        "tool_calls": {"close": "<|end_message|>", "content": "json",
                       "open_pattern": r"(?:<\|message_model\|>[^<]*)?<\|content_invoke_tool_json\|>",
                       "repeats": True},
    },
    "start_anchor_pattern": r"<\|end_message\|>|<\|content_model_end_sampling\|>",
}
MARKERS = ["<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
           "<|content_thinking|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>",
           "<|content_invoke_tool_json|>", "<|content_image|>", "<|content_xml|>", "<|end_message|>",
           "<|content_model_end_sampling|>", "<|begin_of_text|>", "<|endoftext|>"]
# The structure of Inkling 2's template at toy scale: an effort line, then each message as its markers wrap it.
INK_TEMPLATE = ("{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none "
                "else 0.9 -%}{{- '<|message_system|><|content_text|>' ~ ('w3' if eff == 'none' else 'w4') "
                "~ '<|end_message|>' -}}{%- for m in messages -%}{%- if m.role == 'user' -%}"
                "{{- '<|message_user|><|content_text|>' ~ m.content ~ '<|end_message|>' -}}{%- else -%}"
                "{%- if m.reasoning_content -%}{{- '<|message_model|><|content_thinking|>' ~ m.reasoning_content "
                "~ '<|end_message|>' -}}{%- endif -%}{%- if m.content or not m.reasoning_content -%}"
                "{{- '<|message_model|><|content_text|>' ~ m.content ~ '<|end_message|>' -}}{%- endif -%}"
                "{{- '<|content_model_end_sampling|>' -}}{%- endif -%}{%- endfor -%}")
# Replies of the real model, verbatim: Inkling 2 Mini under mlx-lm in ml-explore/mlx-lm#2086's description (whole),
# and this engine's on a 16 GB Mac (2026-11-24, the server's default flags, cut while it still thought; kept up to
# its first word the public tree's name check would flag).
INK_WHOLE = '<|message_model|><|content_thinking|>The user has provided an incomplete sentence: "The secret to baking a good cake is". They likely want me to complete it or discuss the secret to baking a good cake. This is a general knowledge/culinary question. I should provide a helpful, informative answer about the key factors in baking a good cake.\n\nKey elements of baking a good cake:\n- Proper ingredient measurement (especially flour and sugar)\n- Room temperature ingredients\n- Accurate oven temperature\n- Don\'t overmix\n- Proper mixing technique\n- Fresh ingredients\n- Patience/not opening the oven door too much\n- Proper cooling\n\nI should give a concise but comprehensive answer that completes the sentence naturally. Since the prompt is incomplete, I can either complete it or explain the secret. I\'ll provide a thoughtful response about the secret being a combination of precision, technique, and patience.\n\nLet me craft a good response that addresses the incomplete sentence by providing the answer.<|end_message|><|message_model|><|content_text|>The secret to baking a good cake is a combination of precision, technique, and patience. Accurate ingredient measurements—especially for flour and sugar—are critical, as even small deviations can affect the texture and rise. Using room-temperature ingredients helps everything emulsify properly, while avoiding overmixing prevents the cake from becoming dense and tough.\n\nBeyond the ingredients, proper oven temperature and timing are essential. An oven that is too hot can cause the cake to bake unevenly or collapse, while opening the door too often can cause it to sink. Finally, allowing the cake to cool completely before frosting or slicing ensures it sets correctly and holds its shape.\n\nIn short, the secret lies in respecting the process: measure carefully, mix gently, and give the cake the time it needs to rise and set.<|end_message|>'
INK_CUT = '<|message_model|><|content_thinking|>The user asks in Russian: explain simply why the sky is blue, and give two examples of light scattering in everyday life. Need answer in Russian. Need craft concise explanation. Need ensure accuracy: sky blue due to Rayleigh scattering: sunlight contains all colors;'


def part0c(tmp):
    """Inkling 2's replies split into reasoning and answer with no marker left, streamed in random pieces as whole;
    a template with no reply format keeps the </think> split; a later turn feeds what the stock template renders."""
    from mlx_lm.utils import load_tokenizer
    import tools as toolfmt
    d = tmp / "ink"
    write_tokenizer(d, specials=MARKERS, template=INK_TEMPLATE, extra={"response_template": RESPONSE})
    tok = load_tokenizer(d)
    marks = toolfmt.reply_marks(tok, d)
    assert marks["<|content_thinking|>"] == "reasoning" and marks["<|content_text|>"] == "content"
    assert marks["<|content_invoke_tool_json|>"] == "content" and marks["<|end_message|>"] is None
    assert toolfmt.reply_marks(tok, tmp / "tok") is None, "a checkpoint with no reply format got marks"
    rng = np.random.default_rng(5)
    think, answer = INK_WHOLE.split("<|end_message|>")[0], INK_WHOLE.split("<|content_text|>")[1]
    cases = [(INK_WHOLE, think.split("<|content_thinking|>")[1], answer.split("<|end_message|>")[0]),
             (INK_CUT, INK_CUT.split("<|content_thinking|>")[1], ""),
             ("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\"}<|end_message|>",
              "", "{\"name\":\"get_weather\"}")]
    for text, want_r, want_a in cases:
        assert toolfmt.split_think(text, marks) == (want_r, want_a)
        for _ in range(20):
            sp, got, i = toolfmt.ThinkSplit(marks), ["", ""], 0
            while i < len(text):
                n = int(rng.integers(1, 40))
                for j, part in enumerate(sp.feed(text[i:i + n])):
                    got[j] += part
                i += n
            rest = sp.flush()
            assert (got[0] + rest[0], got[1] + rest[1]) == (want_r, want_a), "pieces part from the whole split"
        assert "<|" not in want_r + want_a
    # The </think> split (Qwen, Gemma 4, Flash-Next: no reply format) as before, in pieces too.
    text = "Hmm, a < b </th and </think>\n\n\nDone: <b>ok</b>"
    for _ in range(20):
        sp, got, i = toolfmt.ThinkSplit(), ["", ""], 0
        while i < len(text):
            n = int(rng.integers(1, 6))
            for j, part in enumerate(sp.feed(text[i:i + n])):
                got[j] += part
            i += n
        rest = sp.flush()
        assert ((got[0] + rest[0]).strip(), got[1] + rest[1]) == ("Hmm, a < b </th and", "Done: <b>ok</b>")
    assert toolfmt.split_think(text) == ("Hmm, a < b </th and", "Done: <b>ok</b>")
    # A later turn: the engine's continuation after a reply equals the stock template's render of the conversation,
    # the assistant turn given back split (reasoning_content and content), whole or cut while thinking.
    llm = moe_stream.StreamingLLM.__new__(moe_stream.StreamingLLM)
    llm.tokenizer, llm.model_path, llm.thinking, llm._tools = tok, str(d), False, None
    llm.marks, llm._tpl = marks, llm._learn_template()
    enc = lambda s: toolfmt.encode(tok, s, add_special_tokens=False)
    u1, u2 = "w7 w8", "w9 w10"
    for raw in ("<|message_model|><|content_thinking|>w11 w12<|end_message|>"
                "<|message_model|><|content_text|>w13 w14<|end_message|>",
                "<|message_model|><|content_thinking|>w11 w12"):
        llm._last_raw = raw
        first = llm._raw_render([{"role": "user", "content": u1}])
        ids = enc(first) + enc(raw) + enc(llm._next_chunk(u2, False)[0])
        msgs = [{"role": "user", "content": u1}, llm._assistant(raw), {"role": "user", "content": u2}]
        stock = enc(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, reasoning_effort="none"))
        assert ids == stock, (tok.decode(ids), tok.decode(stock))
    print("  0. Inkling replies split with no marker left, in pieces as whole; </think> as before; turn 2 as stock renders it")


def part0b(out):
    """install() refuses Inkling 2 with one line on an MLX whose gather_qmm takes no global scale, checked on any MLX
    by switching the capability off."""
    real = stream_fast._gather_gs
    stream_fast._gather_gs = lambda: False
    try:
        stream_fast.install(slim(out), out, resident=RES, native=False)
    except ValueError as e:
        assert "Inkling 2 needs MLX >= 0.32.3 (gather_qmm global_scale)" in str(e), e
    else:
        raise AssertionError("install did not refuse Inkling 2 without gather_qmm's global scale")
    finally:
        stream_fast._gather_gs = real
    print("  0. install refuses Inkling 2 where gather_qmm has no global scale")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        part0(Path(tmp))
        part0c(Path(tmp))
    if stream_fast.BACKEND != "metal":
        print(f"test_inkling2: skipped (Inkling 2 streams on Metal only, this is {stream_fast.BACKEND})")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "pack"
        build(src)
        pack(src, out)
        part0b(out)
        if not stream_fast._gather_gs():
            print(f"test_inkling2: skipped (MLX {mx.__version__}'s gather_qmm takes no nvfp4 global scale; "
                  f"0.32.3 does)")
            return
        part1(src, out)
        part2(src, out)
        part3(src, out)
    print("test_inkling2: all passed")


if __name__ == "__main__":
    main()
