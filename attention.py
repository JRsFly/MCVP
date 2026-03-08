import inspect
import math
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.utils import logging
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

logger = logging.get_logger(__name__)

_flash_supports_window_size = False
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input

    _flash_supports_window_size = 'window_size' in list(inspect.signature(flash_attn_func).parameters)
    has_flash_attn = True
except ImportError:
    has_flash_attn = False


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def normalize_weights(weights: torch.Tensor) -> torch.Tensor:
    w_max = torch.max(weights)
    w_min = torch.min(weights)
    if w_min == w_max:
        return weights.clone()
    return (weights - w_min) / (w_max - w_min)


def retain_top_k_dimensions_global(vectors: torch.Tensor, top_k_ratio: float = 0.9) -> torch.Tensor:
    original_shape = vectors.shape
    flat_vectors = vectors.view(-1)
    k = max(1, int(flat_vectors.numel() * top_k_ratio))
    importance = flat_vectors.abs()
    threshold = torch.topk(importance, k, largest=True).values[-1]
    mask = importance >= threshold
    return (flat_vectors * mask.float()).view(original_shape)


def _apply_custom_attention_modification(self, attn_weights, img_start_idx, img_end_idx):
    current_img_attn = attn_weights[:, :, -1, img_start_idx:img_end_idx]
    img_attn_old_max = current_img_attn.max()
    img_attn_old_min = current_img_attn.min()

    with torch.no_grad():
        current_probs = torch.softmax(attn_weights, dim=-1)
        visual_prob_sum = current_probs[:, :, -1, img_start_idx:img_end_idx].sum(dim=-1, keepdim=True)
        dynamic_beta = self.beta * visual_prob_sum

    if getattr(self, "last_layers", None) is not None:
        device = attn_weights.device
        n = self.lmax
        weights = torch.ones(n, dtype=torch.float32, device=device)

        if getattr(self.last_layers, "last_attn_matrix", None) is None:
            self.last_attn_matrix = torch.zeros((n, *current_img_attn.shape), device=device)
            new_entry = normalize_weights(
                retain_top_k_dimensions_global(current_img_attn.abs(), top_k_ratio=self.loss_rate)
            ).unsqueeze(0)
            self.last_attn_matrix = torch.cat([self.last_attn_matrix[1:], new_entry], dim=0)
            attn_weights[:, :, -1, img_start_idx:img_end_idx] = normalize_weights(current_img_attn)
        else:
            weight_shape = [n] + [1] * (self.last_layers.last_attn_matrix.dim() - 1)
            expanded_weights = weights.view(weight_shape)

            numerator = (self.last_layers.last_attn_matrix * expanded_weights).sum(dim=0)
            mean_last_attn = numerator / expanded_weights.sum()

            injection_term = mean_last_attn.abs() * dynamic_beta
            updated_img_attn = normalize_weights(normalize_weights(current_img_attn) + injection_term)

            attn_weights[:, :, -1, img_start_idx:img_end_idx] = updated_img_attn

            new_entry = normalize_weights(
                retain_top_k_dimensions_global(updated_img_attn.abs(), top_k_ratio=self.loss_rate)
            ).unsqueeze(0)
            self.last_attn_matrix = torch.cat(
                [self.last_layers.last_attn_matrix[1:], new_entry], dim=0
            )

    attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
            attn_weights[:, :, -1, img_start_idx:img_end_idx] * (img_attn_old_max - img_attn_old_min) + img_attn_old_min
    )

    return attn_weights


def llama_new_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        layer: int = 0,
        use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()
    num_kv_heads = getattr(self, "num_key_value_heads", self.num_heads)

    query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, self.head_dim).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(f"Cache structure changed. Use {self.__class__.__name__} with a layer index.")
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    num_key_value_groups = self.num_heads // num_kv_heads
    if num_key_value_groups > 1:
        key_states = repeat_kv(key_states, num_key_value_groups)
        value_states = repeat_kv(value_states, num_key_value_groups)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.max(attn_weights,
                                 torch.tensor(torch.finfo(attn_weights.dtype).min, device=attn_weights.device))

    if getattr(self, "use_attn", False):
        attn_weights = _apply_custom_attention_modification(
            self, attn_weights, self.img_start_idx, self.img_end_idx
        )

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)

    attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value


def llama_modify(model, start_layer, end_layer, use_attn, loss_rate, beta, lamda, use_cfg,
                 img_start_idx, img_end_idx, lmax=8):
    for i in range(start_layer, end_layer):
        layer_attn = model.model.layers[i].self_attn

        params = {
            "use_attn": use_attn, "loss_rate": loss_rate, "beta": beta,
            "lamda": lamda, "use_cfg": use_cfg, "img_start_idx": img_start_idx,
            "img_end_idx": img_end_idx, "layer": i, "start_layer": start_layer,
            "end_layer": end_layer, "lmax": lmax, "last_attn_matrix": None
        }
        for k, v in params.items():
            setattr(layer_attn, k, v)

        if i == start_layer and i > 0:
            model.model.layers[i - 1].self_attn.last_attn_matrix = None

        layer_attn.last_layers = model.model.layers[i - 1].self_attn if i > 0 else None
        layer_attn.forward = types.MethodType(llama_new_forward, layer_attn)