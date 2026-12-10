"""Generate GSM8K prompts with an exact offline chat token budget."""

import json
import logging
import random
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

from generate_dataset import (
    _abort_dataset_failed,
    _truncate_or_pad_text,
    create_dataset,
    sample_target_length,
    write_data,
)


def resolve_chat_tokenizer_mode(model_path, tokenizer_mode):
    if tokenizer_mode != "auto":
        return tokenizer_mode

    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return "hf"

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    model_type = config.get("model_type")
    if model_type in ("deepseek_v4", "deepseek_v41"):
        return model_type
    return "hf"


def load_chat_tokenizer(model_path, tokenizer_mode):
    tokenizer_mode = resolve_chat_tokenizer_mode(model_path, tokenizer_mode)
    logging.info("Offline chat tokenizer mode: %s", tokenizer_mode)
    if tokenizer_mode in ("deepseek_v4", "deepseek_v41"):
        try:
            if tokenizer_mode == "deepseek_v4":
                from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer as tokenizer_cls
            else:
                from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer as tokenizer_cls
        except ImportError as error:
            raise RuntimeError(
                f"{tokenizer_mode} requires a vLLM build with its dedicated tokenizer"
            ) from error
        return tokenizer_cls.from_pretrained(model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template. Select the deployment's chat tokenizer mode.")
    return tokenizer


def count_chat_tokens(tokenizer, text, chat_kwargs):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        **chat_kwargs,
    )
    # Transformers can return a BatchEncoding. The vLLM wrapper returns IDs directly.
    return len(rendered if isinstance(rendered, list) else rendered["input_ids"])


def fit_chat_prompt(tokenizer, suffix, target, chat_kwargs, prefix=""):
    """Fit and verify one prompt while preserving the given prefix text."""
    def count(text):
        return count_chat_tokens(tokenizer, text, chat_kwargs)
    prompt = prefix + suffix
    actual = count(prompt)
    if actual == target:
        return prompt

    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    estimate = max(0, min(len(suffix_ids), len(suffix_ids) + target - actual))
    # Tokenization at the joins can shift the length. Verify each candidate.
    for length in range(estimate, max(-1, estimate - 32), -1):
        if length == len(suffix_ids):
            base = prompt
        else:
            base = prefix + tokenizer.decode(
                suffix_ids[:length], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        gap = target - count(base)
        if gap == 0:
            return base
        if gap > 0:
            for repeats in range(max(1, gap - 2), gap + 3):
                candidate = base + " x" * repeats
                if count(candidate) == target:
                    return candidate
    raise ValueError(
        f"Cannot fit a chat prompt to {target} tokens with the requested prefix. "
        "Increase the input length or reduce the prefix ratio."
    )


def create_rendered_dataset(
    model_path, save_path, input_len, number, *,
    tokenizer_mode, chat_kwargs,
    prefix_cache=False, dp=1, repeat_rate=0, seed=1, prefix_num=1,
    length_mean=None, length_std=None, length_min=None, length_max=None,
):
    if min(input_len, number, dp, prefix_num) < 1:
        raise ValueError("Input length and dataset counts must be positive.")
    rng = random.Random(seed)
    targets = [
        sample_target_length(rng, input_len, length_mean, length_std, length_min, length_max)
        for _ in range(number)
    ]

    tokenizer = load_chat_tokenizer(model_path, tokenizer_mode)
    overhead = count_chat_tokens(tokenizer, "", chat_kwargs)
    budgets = [target - overhead for target in targets]
    if min(budgets) < 1:
        raise ValueError(f"Every input target must leave room after {overhead} chat template tokens.")

    warmups = []
    if prefix_cache:
        # Apply the ratio to the estimated body budget so the template fits too.
        common_lengths = [int(budget * repeat_rate) for budget in budgets]
        if max(common_lengths):
            prefix_pool = create_dataset(model_path, max(common_lengths), prefix_num, 1)
            if prefix_pool is None:
                _abort_dataset_failed()
        else:
            prefix_pool = [""] * prefix_num

        if repeat_rate >= 1:
            # Preserve the legacy DP ordering when requests reuse whole prompts.
            warmups = [
                fit_chat_prompt(tokenizer, text, max(targets), chat_kwargs)
                for text in prefix_pool
                for _ in range(dp)
            ]
            samples = [
                fit_chat_prompt(tokenizer, warmups[index % len(warmups)], target, chat_kwargs)
                for index, target in enumerate(targets)
            ]
        else:
            warmups = [text for text in prefix_pool for _ in range(dp)]
            suffix_count = max(budget - common for budget, common in zip(budgets, common_lengths))
            suffix_pool = create_dataset(model_path, suffix_count, number, 0)
            if suffix_pool is None:
                _abort_dataset_failed()
            samples = []
            for index, (target, common, suffix) in enumerate(zip(targets, common_lengths, suffix_pool)):
                prefix = _truncate_or_pad_text(tokenizer, prefix_pool[index % prefix_num], common) if common else ""
                samples.append(fit_chat_prompt(tokenizer, f" {seed}:{index} {suffix}", target, chat_kwargs, prefix))
    else:
        pool = create_dataset(model_path, max(budgets), number, 0)
        if pool is None:
            _abort_dataset_failed()
        samples = [
            fit_chat_prompt(tokenizer, text, target, chat_kwargs)
            for text, target in zip(pool, targets)
        ]

    directory = Path(save_path).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # A fresh directory prevents reuse with a different renderer or request configuration.
    run_path = Path(tempfile.mkdtemp(prefix="GSM8K-rendered-", dir=directory))
    dataset_path = run_path / "test.jsonl"
    write_data(dataset_path, samples, None)
    prefix_path = ""
    if warmups:
        prefix_path = str(run_path / "prefix.jsonl")
        write_data(prefix_path, warmups, None)
    return prefix_path, str(dataset_path)
