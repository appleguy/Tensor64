"""The five backbones and four hashed n-gram tables used in the main paper."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MODEL_NAMES = ("nanochat-26m", "nanochat-50m", "gpt2-30m", "llama-31m", "llama-322m")


class NgramLM(nn.Module):
    def __init__(self, name, rows=262141, seed=44):
        super().__init__()
        from transformers import (
            GPT2Config,
            GPT2LMHeadModel,
            LlamaConfig,
            LlamaForCausalLM,
        )

        torch.manual_seed(seed)
        self.family = "gpt2" if name == "gpt2-30m" else "llama"
        self.rows = rows
        source = json.loads(
            Path(__file__).with_name("backbone_configs.json").read_text()
        )[self.family]
        if self.family == "gpt2":
            source.update(
                vocab_size=8192,
                n_positions=2048,
                n_ctx=2048,
                n_embd=512,
                n_layer=8,
                n_head=8,
                n_inner=2048,
                attn_pdrop=0.0,
                resid_pdrop=0.0,
                embd_pdrop=0.0,
                bos_token_id=0,
                eos_token_id=0,
                use_cache=False,
                tie_word_embeddings=True,
            )
            cfg = GPT2Config.from_dict(source)
        else:
            large = name == "llama-322m"
            source.update(
                vocab_size=8192,
                max_position_embeddings=2048,
                hidden_size=960 if large else 512,
                num_hidden_layers=32 if large else 8,
                num_attention_heads=15 if large else 8,
                num_key_value_heads=5 if large else 2,
                intermediate_size=2560 if large else 1408,
                initializer_range=0.02,
                rope_theta=10000.0,
                rms_norm_eps=1e-5,
                attention_dropout=0.0,
                use_cache=False,
                tie_word_embeddings=large,
            )
            cfg = LlamaConfig.from_dict(source)
        cfg._attn_implementation = "sdpa"
        self.backbone = (
            GPT2LMHeadModel if self.family == "gpt2" else LlamaForCausalLM
        )(cfg)
        width = cfg.hidden_size // 4
        self.tables = nn.ModuleList(
            [nn.Embedding(rows + 2 * i, width, dtype=torch.bfloat16) for i in range(4)]
            if rows
            else []
        )
        with torch.no_grad():
            for table in self.tables:
                table.weight.zero_()

    def addresses(self, ids):
        key = ids.clone()
        addresses = []
        for order in (2, 3):
            previous = F.pad(ids, (order - 1, 0), value=8192)[:, : ids.shape[1]]
            key = key + previous * 8193 ** (order - 1)
            for branch in range(2):
                i = (order - 2) * 2 + branch
                addresses.append(key.remainder(self.rows + 2 * i))
        return addresses

    def forward(self, ids, targets=None, reduction="mean"):
        x = self.backbone.get_input_embeddings()(ids)
        if self.rows:
            values = torch.cat(
                [t(a) for t, a in zip(self.tables, self.addresses(ids))], -1
            )
            x = x + values.to(x.dtype)
        body = (
            self.backbone.transformer if self.family == "gpt2" else self.backbone.model
        )
        hidden = body(inputs_embeds=x, use_cache=False, return_dict=False)[0]
        logits = self.backbone.lm_head(hidden).float()
        if targets is None:
            return logits
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction=reduction,
            ignore_index=-1,
        )


def build_model(name, rows=262141, seed=44, device="cpu"):
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name}")
    if name.startswith("nanochat"):
        from .nanochat import GPT, GPTConfig

        depth, width = (6, 384) if name == "nanochat-26m" else (8, 512)
        torch.manual_seed(seed)
        # Allocation on meta avoids consuming RNG before the explicit initialization.
        with torch.device("meta"):
            model = GPT(
                GPTConfig(
                    vocab_size=8192,
                    n_layer=depth,
                    n_embd=width,
                    n_head=width // 128,
                    n_kv_head=width // 128,
                    oe_m=rows,
                )
            )
        model.to_empty(device=device)
        model.init_weights()
        return model
    return NgramLM(name, rows, seed).to(device)


def tables(model):
    return model.oe_tables if hasattr(model, "oe_tables") else model.tables


def recipe(name, finetune=False):
    nano = name.startswith("nanochat")
    large = name == "llama-322m"
    cfg = dict(
        updates=953 if nano else 7630 if large else 7624,
        batch_rows=256 if nano else 64 if large else 32,
        microbatch=4 if large else 32,
        warmup=0 if nano else 250 if large else 256,
        backbone_lr=0.0006 if large else 0.001,
        table_lr=0.0018 if large else 0.003,
        first_row=0,
        lr_factor=1.0,
    )
    if finetune:
        cfg.update(
            updates=381,
            batch_rows=32,
            warmup=20,
            first_row=0 if large else 243968,
            lr_factor=0.0125 if nano or large else 0.1,
        )
    return cfg
