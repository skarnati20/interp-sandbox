"""Memory-bounded QSA indexer scores for frozen Qwen4 exact-prefix replay.

Implements the same compressed-key scoring as the Apache-2.0 Transformers
Qwen4MoeTextQSAIndexer, processing independent query positions in chunks.
The complete prompt, projections, compression, masks and top-k policy remain
unchanged. This does not chunk the language-model input or quantized projections.
"""
import math
from types import MethodType

import torch


def group_scores(query, keys, chunk_size):
    """Equivalent to (query.float() @ keys.T).relu().sum(heads) / sqrt(d)."""
    batch, length, _, width = query.shape
    result = torch.empty((batch, length, keys.shape[1]), device=query.device, dtype=torch.float32)
    transposed = keys.transpose(-1, -2).float().unsqueeze(1)
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        scores = torch.matmul(query[:, start:stop].float(), transposed)
        result[:, start:stop] = scores.relu().sum(dim=-2) / math.sqrt(width)
    return result


def install_query_chunking(model, chunk_size):
    """Replace only the temporary indexer score calculation, in inference mode."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextQSAIndexer, apply_rotary_pos_emb, prepare_compression_groups, select_compression_indices)

    if type(chunk_size) is not int or not 1 <= chunk_size <= 1024:
        raise ValueError("QSA replay query chunk size must be between1and1024")

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if self.training or torch.is_grad_enabled() or kwargs.get('past_key_values') is not None:
            raise ValueError("Chunked QSA scores are for frozen, non-cached replay only")
        if cache is not None:
            raise ValueError("Exact-prefix replay must start without a cache")
        batch, length, _ = hidden_states.shape
        cos, sin = position_embeddings
        projected = self.index_qk_proj(hidden_states)
        query, keys = torch.split(projected, [self.index_n_heads * self.index_head_dim,
                                              self.index_kv_heads * self.index_head_dim], dim=-1)
        shape = (batch, length, -1, self.index_head_dim)
        query = apply_rotary_pos_emb(self.q_layernorm(query.reshape(*shape)), cos=cos, sin=sin, unsqueeze_dim=2)
        keys = keys.reshape(*shape).squeeze(2)
        rope_width = cos.shape[-1]
        states = torch.cat((keys, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim=-1)
        groups, _ = prepare_compression_groups(states, attention_mask, group_size=self.compress_ratio, tail=None)
        grouped_keys, grouped_cos, grouped_sin = groups.split([self.index_head_dim, rope_width, rope_width], dim=-1)
        keys = self.k_layernorm(grouped_keys.float().mean(dim=2).to(keys.dtype))
        keys = apply_rotary_pos_emb(keys.unsqueeze(2), cos=grouped_cos[:, :, 0],
                                   sin=grouped_sin[:, :, 0], unsqueeze_dim=2).squeeze(2)
        scores = group_scores(query, keys, chunk_size)
        return select_compression_indices(scores, attention_mask, self.token_budget, group_size=self.compress_ratio)

    modules = [module for module in model.modules() if isinstance(module, Qwen4MoeTextQSAIndexer)]
    if not modules:
        raise ValueError("No pinned Qwen4 QSA indexer modules were found")
    for module in modules:
        module.forward = MethodType(forward, module)
    return len(modules)
