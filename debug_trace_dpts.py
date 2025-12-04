#!/usr/bin/env python
"""
Debug script for DPTS: inspect one MATH example and trace DPTS search.

Usage (from DPTS repo root, after activating your env):

    python debug_trace_dpts.py

Assumptions:
- You run this from /lus/grand/projects/VeloC/atkia/dpts/DPTS
- Your env can already run `python main.py ...` (models install correctly)
- You’ve already applied your local fixes (e.g., stub `importance`, remove
  manual past_key_values if needed)

This script does two main things:
  1) Prints raw dataset entry + final prompt for one MATH example.
  2) Monkey-patches CoT_DPTS_Searcher to log PRM calls and UCB scores,
     then calls main.main() with your usual arguments.
"""

import os
import sys
import json
from functools import wraps

# ---------------------------------------------------------------------
# 1. Inspect a single dataset example (raw -> prompt -> answer)
# ---------------------------------------------------------------------

def inspect_one_math_example():
    """
    Load the 'math' dataset via DPTS' own dataset loader and print:
      - raw question text
      - constructed prompt given to the LLM
      - ground-truth answer
    """
    from inferenceKit.data_config import supported_dataset

    # 'math' must be a key in supported_dataset (as you already use --data math)
    if "math" not in supported_dataset:
        raise RuntimeError(f"'math' not found in supported_dataset keys: {list(supported_dataset.keys())}")

    MathDataset = supported_dataset["math"]

    # Try to construct the default split (most likely 'test' or 'val')
    # If this throws, adjust the keyword arguments to match MathDataset.__init__.
    ds = MathDataset(split="test")

    sample = ds[0]  # first example

    print("=" * 80)
    print("DATASET SAMPLE [index 0]")
    print("=" * 80)
    for k, v in sample.items():
        if isinstance(v, str):
            shown = v if len(v) < 400 else v[:400] + "... [TRUNCATED]"
        else:
            shown = v
        print(f"{k}:")
        print(shown)
        print("-" * 40)

    print("""
Interpretation:

- sample['index']  : problem id inside the benchmark
- sample['input']  : FULL prompt that will be sent to the LLM
                     (instruction template + question text)
- sample['answer'] : ground-truth solution (typically LaTeX for MATH)
""")


# ---------------------------------------------------------------------
# 2. Instrument CoT_DPTS_Searcher to log PRM calls + UCB scores
# ---------------------------------------------------------------------

def patch_dpts_searcher_logging():
    """
    Monkey-patch CoT_DPTS_Searcher so we can see:
      - when a node is rewarded (PRM call)
      - what text goes into the PRM
      - reward values
      - Q, N, reward_score, and UCB for nodes during selection
    """
    # Import the DPTS-specific CoT searcher
    from inferenceKit.models.generation.cot.llm_dpts import CoT_DPTS_Searcher

    # ---- Patch _reward ------------------------------------------------
    orig_reward = CoT_DPTS_Searcher._reward

    @wraps(orig_reward)
    def debug_reward(self, path, end_node):
        # 'end_node' should have .seq (token ids) and maybe .text cached
        try:
            # Many SeqNode implementations store token ids in end_node.seq
            seq = getattr(end_node, "seq", None)
            text = None
            if seq is not None and hasattr(self, "tokenizer") and self.tokenizer is not None:
                try:
                    text = self.tokenizer.batch_decode(
                        seq,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                except Exception:
                    # Fallback: some implementations store text directly
                    text = getattr(end_node, "text", None)
            else:
                text = getattr(end_node, "text", None)
        except Exception:
            text = "<failed to decode>"

        reward_val = orig_reward(self, path, end_node)

        print("=" * 80)
        print("[DPTS DEBUG] PRM reward computed for an end node")
        print("- Node id:       ", getattr(end_node, "id", None))
        print("- Depth:         ", getattr(end_node, "depth", None))
        print("- Raw reward obj:", reward_val)
        print("- Decoded text (truncated):")
        if isinstance(text, list):
            txt = text[0] if len(text) > 0 else ""
        else:
            txt = text or ""
        if len(txt) > 500:
            txt_show = txt[:500] + "... [TRUNCATED]"
        else:
            txt_show = txt
        print(txt_show)
        print("=" * 80)

        return reward_val

    CoT_DPTS_Searcher._reward = debug_reward

    # ---- Patch _compute_ucb_score ------------------------------------
    if hasattr(CoT_DPTS_Searcher, "_compute_ucb_score"):
        orig_ucb = CoT_DPTS_Searcher._compute_ucb_score

        @wraps(orig_ucb)
        def debug_ucb(self, node):
            ucb = orig_ucb(self, node)
            print("[DPTS DEBUG] UCB score")
            print("  node id       :", getattr(node, "id", None))
            print("  depth         :", getattr(node, "depth", None))
            print("  Q             :", getattr(node, "Q", None))
            print("  N             :", getattr(node, "N", None))
            print("  reward_score  :", getattr(node, "reward_score", None))
            print("  UCB           :", ucb)
            return ucb

        CoT_DPTS_Searcher._compute_ucb_score = debug_ucb

    # ---- Optional: Patch _expand to see branching --------------------
    if hasattr(CoT_DPTS_Searcher, "_expand"):
        orig_expand = CoT_DPTS_Searcher._expand

        @wraps(orig_expand)
        def debug_expand(self, node_or_nodes):
            if isinstance(node_or_nodes, (list, tuple, set)):
                        nodes = list(node_or_nodes)
            else:
                        nodes = [node_or_nodes]
            node_ids = [getattr(n, "id", None) for n in nodes]
            print("[DPTS DEBUG] Expanding node(s):", node_ids)
            children = orig_expand(self, node_or_nodes)
            if isinstance(children, (list, tuple, set)):
                        child_nodes = list(children)

            else:
                        child_nodes = [children]
            child_ids = [getattr(c, "id", None) for c in child_nodes]
            print("  -> produced children:", child_ids)
            return children

        CoT_DPTS_Searcher._expand = debug_expand

    print("[DPTS DEBUG] CoT_DPTS_Searcher patched with logging.")


# ---------------------------------------------------------------------
# 3. Run main() with patched searcher for a full DPTS run
# ---------------------------------------------------------------------

def run_main_with_logging():
    """
    Call main.main() with the same arguments you normally use, but with
    CoT_DPTS_Searcher instrumented.

    Adjust sys.argv below to match the command you’ve been using.
    """

    # IMPORTANT: edit these arguments to match what works for you.
    # This is the version you showed earlier:
    #
    # python main.py \
    #   --config configs/inference/DPTS.json \
    #   --work-dir ./results \
    #   --exp-name debug-math-qwen1p5b_noFA \
    #   --data math \
    #   --model qwen-1.5b \
    #   --reward_model mistral_prm-7b \
    #   --dtype bfloat16 \
    #   --debug
    #
    # We emulate that here:
    sys.argv = [
        "main.py",
        "--config", "configs/inference/DPTS.json",
        "--work-dir", "./results",
        "--exp-name", "debug-math-llama1b_trace",
        "--data", "math",
        "--model", "llama-1b",
        "--reward_model", "mistral_prm-7b",
        "--dtype", "bfloat16",
        "--debug",
    ]

    # Now we import main AFTER patching the searcher
    import main
    print("[DPTS DEBUG] Starting main.main() with patched searcher...")
    main.main()
    print("[DPTS DEBUG] main.main() finished.")


# ---------------------------------------------------------------------
# 4. Entry point
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # 1) Show a single dataset example (raw -> prompt -> answer)
    inspect_one_math_example()

    # 2) Patch the DPTS searcher to log PRM + UCB
    patch_dpts_searcher_logging()

    # 3) Run the normal pipeline with logging turned on
    run_main_with_logging()

