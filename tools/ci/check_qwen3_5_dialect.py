#!/usr/bin/env python3
"""The Qwen3.5-MoE vision dialect must be a pure RENAMING, and nothing else.

`convert.py`'s SOURCE_DIALECTS["qwen3_5_moe"] lifts the text stack out of the
multimodal wrapper the vision checkpoints ship (`Qwen3.5-35B-A3B`, `-122B-A10B`,
`-397B-A17B`): the decoder nested at `model.language_model.*` becomes `model.*`,
the vision tower at `model.visual.*` is dropped, and the `mtp.*` head is
excluded. Unlike MiniMax-M3 there is no suffix map and no expert respelling —
every text tensor is already spelled the way the loader binds it — so the whole
dialect is one leading rewrite and one drop.

Nothing else in the repository can check that. The committed fixture is the flat
`qwen3_5_moe_text` checkpoint, so the conformance ladder runs without ever
touching the rewrite; the real vision checkpoints run to tens of gigabytes. A
wrong entry is invisible until admission drops a tensor on a real checkpoint, and
a DROPPED tensor is the failure this codebase keeps paying for, because the model
still loads.

So this manufactures the missing input: it rewrites the committed fixture INTO
the wrapper dialect — nesting the decoder, bolting on a token vision tower and a
token MTP head — converts both, and asserts the two containers describe the same
weights, byte for byte.

What that proves, precisely:

  * every production name the rewrite claims maps onto a name the loader binds,
    because convert.py's completeness check refuses anything unaccounted for and
    this feeds it a checkpoint made only of wrapper names;
  * the vision tower is dropped by the STATED `model.visual.` rule, since a tower
    module the rule did not name would land in `unclaimed`;
  * the MTP head is dropped by the top-level `mtp.` rule, not by accident;
  * the expert payload and every dense tensor are byte-identical across the two
    dialects — the nesting moved names and touched no bytes.

Exits 77 (ctest's "skipped") when numpy or safetensors is missing, so an
incomplete environment reports as skipped instead of passing silently.

Usage:  python tools/ci/check_qwen3_5_dialect.py <repo_root> [work_dir]
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FIXTURE = "Qwen3.5-MoE-Tiny"


def emit_wrapper_checkpoint(fixture: Path, dest: Path) -> None:
    """Rewrite the flat fixture into the multimodal wrapper the vision repos ship."""
    import numpy as np
    from safetensors.numpy import load_file, save_file

    src = load_file(str(fixture / "model.safetensors"))
    cfg = json.loads((fixture / "config.json").read_text(encoding="utf-8"))
    d_model = int(cfg["hidden_size"])
    out: dict[str, "np.ndarray"] = {}

    # The nesting, and ONLY the nesting: `model.*` -> `model.language_model.*`,
    # with `lm_head.weight` left top-level exactly as the real checkpoints keep
    # it. No suffix changes — the text stack is spelled identically in both.
    for name, tensor in src.items():
        if name == "lm_head.weight":
            out[name] = tensor
        elif name.startswith("model."):
            out["model.language_model." + name[len("model."):]] = tensor
        else:
            # The fixture carries nothing else, but fail loud rather than
            # silently misfiling a tensor a future fixture might add.
            raise SystemExit(f"unexpected fixture tensor with no 'model.' root: {name}")

    # A token vision tower and a token MTP head, so BOTH drop rules are exercised
    # rather than merely declared. Shapes are irrelevant — what is under test is
    # that these names are dropped by stated rules instead of landing in
    # `unclaimed`. The tower module kinds mirror the real `model.visual.*`
    # inventory (patch_embed, blocks, merger, pos_embed).
    for name in ("model.visual.patch_embed.proj.weight",
                 "model.visual.blocks.0.attn.qkv.weight",
                 "model.visual.merger.linear_fc1.weight",
                 "model.visual.pos_embed.weight",
                 "mtp.fc.weight",
                 "mtp.norm.weight"):
        out[name] = np.zeros((4, d_model), dtype=np.float32)

    dest.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dest / "model.safetensors"))

    # The WRAPPER config: the language model nested under `text_config`, a vision
    # tower declared. `model_type` is the wrapper's `qwen3_5_moe`, which is what
    # traits_for and the dialect key both hang off.
    wrapper = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "text_config": cfg,
        "vision_config": {
            "model_type": "qwen3_5_moe", "depth": 4, "hidden_size": 64,
            "num_heads": 4, "patch_size": 16, "out_hidden_size": d_model,
        },
        "dtype": "float32",
        "torch_dtype": "float32",
    }
    (dest / "config.json").write_text(json.dumps(wrapper, indent=2) + "\n", encoding="utf-8")
    for extra in ("tokenizer.json", "tokenizer_config.json"):
        if (fixture / extra).exists():
            shutil.copy2(fixture / extra, dest / extra)


def convert(repo: Path, model_dir: Path, out: Path) -> None:
    # cwd is tools/admission because convert.py imports compile_tokenizer as a
    # sibling module; the script path is absolute so the two cannot fight.
    cmd = [sys.executable, str((repo / "tools/admission/convert.py").resolve()),
           str(model_dir.resolve()),
           "--out", str(out.resolve()), "--quant", "q4_g",
           "--expert-down", "q6_g", "--group", "128"]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       cwd=str((repo / "tools/admission").resolve()))
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit(f"convert.py failed on {model_dir.name} (exit {r.returncode})")


def main(argv: list[str]) -> int:
    repo = Path(argv[1]) if len(argv) > 1 else Path(".")
    fixture = repo / "tests/fixtures/tiny" / FIXTURE
    if not fixture.is_dir():
        print(f"SKIP: {fixture} not found")
        return 77
    try:
        import numpy as np  # noqa: F401
        from safetensors.numpy import load_file
    except ImportError as e:
        print(f"SKIP: {e}")
        return 77

    work = Path(argv[2]) if len(argv) > 2 else Path(tempfile.mkdtemp(prefix="mm_qwen3_5_"))
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)

    wrapper = work / "wrapper"
    emit_wrapper_checkpoint(fixture, wrapper)

    native_out, wrap_out = work / "c_native", work / "c_wrapper"
    convert(repo, fixture, native_out)
    convert(repo, wrapper, wrap_out)

    failures: list[str] = []

    # ── the expert payload, byte for byte ────────────────────────────────────
    #
    # Both conversions read the same weights through different names and pack them
    # into the same layout, so any disagreement about WHICH tensor is which shows
    # up as different bytes.
    for blob in sorted(p.name for p in native_out.glob("experts-*.bin")):
        a, b = (native_out / blob).read_bytes(), (wrap_out / blob).read_bytes()
        if a != b:
            failures.append(f"expert payload {blob} differs: {len(a)} vs {len(b)} bytes")
    if not list(native_out.glob("experts-*.bin")):
        failures.append("no expert payload was written; the conversion streamed nothing")

    # ── the dense half, name for name ────────────────────────────────────────
    #
    # This family's two dialects differ ONLY by a nesting, so unlike MiniMax there
    # is no fused-vs-split correspondence: the containers must be identical, both
    # directions, or a tensor was moved to the wrong name.
    import numpy as np
    native = load_file(str(native_out / "dense.safetensors"))
    wrap = load_file(str(wrap_out / "dense.safetensors"))

    for name, tensor in sorted(native.items()):
        if name not in wrap:
            failures.append(f"wrapper container is missing {name}")
        elif not np.array_equal(wrap[name], tensor):
            failures.append(f"{name} differs between the two dialects")
    for extra in sorted(set(wrap) - set(native)):
        failures.append(f"wrapper container carries an unexpected tensor: {extra}")

    # ── the linear-attention stack actually survived ─────────────────────────
    #
    # Named explicitly: the whole point of the family is the GDN layers, and
    # "both containers dropped them" would satisfy every assertion above.
    linear = [n for n in wrap if ".linear_attn." in n]
    if not linear:
        failures.append("no linear_attn tensor reached the container; "
                        "the recurrent layers would bind nothing")

    # ── the vision tower and MTP head are declared, not served ───────────────
    cfg = json.loads((wrap_out / "config.json").read_text(encoding="utf-8"))
    if "vision_config" not in cfg:
        failures.append("container config.json dropped vision_config; the plan would "
                        "report a text model that is not one")
    if any(n.startswith("model.visual.") for n in wrap):
        failures.append("a vision tensor reached the container")
    if any(n.startswith("mtp.") for n in wrap):
        failures.append("an MTP tensor reached the container")

    print(f"  fixture       : {FIXTURE}")
    print(f"  dense tensors : {len(native)} native / {len(wrap)} wrapper")
    print(f"  linear_attn   : {len(linear)} tensor(s)")
    print(f"  expert payload: {len(list(native_out.glob('experts-*.bin')))} shard(s), identical")

    if failures:
        print(f"\nFAIL: {len(failures)} problem(s) with the Qwen3.5-MoE vision dialect")
        for f in failures:
            print(f"  {f}")
        return 1
    print("check_qwen3_5_dialect: OK - the vision dialect is a pure nesting rewrite.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
