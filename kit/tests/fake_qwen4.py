"""Un modello finto con i nomi e la struttura dei pesi a 16 bit di Qwen4-35B-A3B (letti dalle intestazioni dei file veri), in piccolo
e con numeri a caso. Serve a provare sulla CPU il codice che legge l'originale (kit/teacher.py) senza scaricare 114 GB.

    python3 fake_qwen4.py CARTELLA [--seed 0]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

P = 'model.language_model.'
CONFIG = dict(hidden_size=64, num_hidden_layers=4, layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
              num_attention_heads=2, num_key_value_heads=1, head_dim=256, partial_rotary_factor=.25, linear_num_key_heads=2, linear_num_value_heads=4,
              linear_key_head_dim=128, linear_value_head_dim=128, indexer_head_dim=128, indexer_n_heads=4, indexer_kv_heads=1, num_experts=8, num_experts_per_tok=2,
              moe_intermediate_size=32, shared_expert_intermediate_size=32, hc_count=4, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=2048, heads_per_ngram=8,
              ngram_size=3, ngram_vocab_size_base=5003, vocab_size=512, eos_token_id=5, bos_token_id=5, rope_parameters=dict(rope_theta=10000000), linear_conv_kernel_dim=4)


def tensors(c, seed=0, table_rows=10000):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape, s=.05: (torch.randn(*shape, generator=g) * s).to(torch.bfloat16)
    D, V, B, rank = c['hidden_size'], c['vocab_size'], c['hc_count'], c['hc_lowrank']
    H, G, HD, KH, VH, E, h = (c[k] for k in ('num_attention_heads', 'num_key_value_heads', 'head_dim', 'linear_num_key_heads', 'linear_num_value_heads', 'num_experts', 'moe_intermediate_size'))
    t = {'lm_head.weight': r(V, D, s=.3), P + 'embed_tokens.weight': r(V, D, s=.5)}

    def gate(p, shares=True):
        t[p + 'hc_norm.weight'], t[p + 'input_mix_weight_down.weight'], t[p + 'input_mix_weight_up.weight'] = r(B * D), r(rank, B * D, s=.2), r(B * D, rank, s=.2)
        if shares:
            t[p + 'block_inject_weight.weight'] = r(B, B * D, s=.2)
    gate(P + 'hyper_connection_mixer.', False)
    for i, kind in enumerate(c['layer_types']):
        p = f'{P}layers.{i}.'
        gate(p + 'attn_hyper_connection.'), gate(p + 'mlp_hyper_connection.')
        if kind == 'linear_attention':
            q, C = p + 'linear_attn.', (2 * KH + VH) * 128
            t[q + 'in_proj_qkv.weight'], t[q + 'in_proj_z.weight'], t[q + 'in_proj_b.weight'], t[q + 'in_proj_a.weight'] = r(C, D, s=.2), r(VH * 128, D, s=.2), r(VH, D, s=.2), r(VH, D, s=.2)
            t[q + 'dt_bias'], t[q + 'conv1d.weight'], t[q + 'A_log'], t[q + 'norm.weight'], t[q + 'out_proj.weight'] = r(VH, s=.5), r(C, 1, 4, s=.5), r(VH, s=.5), 1 + r(128, s=.1), r(D, VH * 128)
        else:
            q = p + 'self_attn.'
            t[q + 'q_proj.weight'], t[q + 'k_proj.weight'], t[q + 'v_proj.weight'], t[q + 'o_proj.weight'] = r(H * 2 * HD, D, s=.2), r(G * HD, D, s=.2), r(G * HD, D, s=.2), r(D, H * HD)
            t[q + 'q_norm.weight'], t[q + 'k_norm.weight'] = r(HD, s=.1), r(HD, s=.1)
            t[q + 'indexer.index_qk_proj.weight'] = r((c['indexer_n_heads'] + c['indexer_kv_heads']) * 128, D, s=.2)
            t[q + 'indexer.q_layernorm.weight'], t[q + 'indexer.k_layernorm.weight'] = r(128, s=.1), r(128, s=.1)
        m = p + 'mlp.'
        t[m + 'gate.weight'], t[m + 'shared_expert_gate.weight'] = r(E, D, s=.5), r(1, D, s=.5)
        t[m + 'shared_expert.gate_proj.weight'], t[m + 'shared_expert.up_proj.weight'], t[m + 'shared_expert.down_proj.weight'] = r(h, D, s=.2), r(h, D, s=.2), r(D, h, s=.2)
        t[m + 'experts.gate_up_proj'], t[m + 'experts.down_proj'] = r(E, 2 * h, D, s=.2), r(E, D, h, s=.2)
        if i + 1 in c['ple_layer_ids']:
            e = p + 'ple.'
            t[e + 'key_proj.weight'], t[e + 'value_proj.weight'] = r(B * D, c['ple_embed_dim'], s=.05), r(D, c['ple_embed_dim'], s=.05)
            for k in ('norm_key', 'norm_query', 'norm_conv'):
                t[e + k + '.weight'] = r(B * D, s=.1)
            t[e + 'conv1d.weight'] = r(B * D, 1, 4, s=.3)
            # la tabella: tante righe quante ne chiedono i primi numeri primi da ngram_vocab_size_base in su
            primes, x = [], c['ngram_vocab_size_base'] - 1
            while len(primes) < (c['ngram_size'] - 1) * c['heads_per_ngram']:
                x += 1
                if x % 2 and all(x % d for d in range(3, math.isqrt(x) + 1, 2)):
                    primes.append(x)
            total = sum(primes)
            for k in range(-(-total // table_rows)):
                t[f'{e}ple_embedding.ngram_embedding.shard_{k}.weight'] = r(table_rows, 128, s=.3)
    return t


def write(folder, seed=0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t = tensors(CONFIG, seed)
    names = sorted(t)
    parts = [[n for n in names if 'ngram_embedding' in n], [n for n in names if 'ngram_embedding' not in n and 'experts' in n], [n for n in names if 'ngram_embedding' not in n and 'experts' not in n]]
    where = {}
    for k, group in enumerate(parts):
        file = f'model-{k + 1:05d}-of-{len(parts):05d}.safetensors'
        save_file({n: t[n] for n in group}, str(folder / file))
        where.update({n: file for n in group})
    (folder / 'model.safetensors.index.json').write_text(json.dumps(dict(metadata={}, weight_map=where)))
    (folder / 'config.json').write_text(json.dumps(dict(model_type='qwen4_moe', text_config=CONFIG)))
    return folder


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('folder'), p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    print(write(a.folder, a.seed))
