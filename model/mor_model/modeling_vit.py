from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union
import torch
import torch.utils.checkpoint
from torch import nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    LossKwargs,
    ModelOutput,
    add_code_sample_docstrings,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    logging,
    replace_return_docstrings,
)
from transformers import PretrainedConfig, ViTConfig
from transformers.utils.deprecation import deprecate_kwarg
from model.kv_caches.cache_utils import Cache, StaticCache, DynamicCache, RecursiveDynamicCache
from model.base_model.modeling_llama import (
    LlamaRMSNorm,
    LlamaMLP,
    LlamaAttention,
    LlamaDecoderLayer,
)
from model.mor_model.modeling_llama import (
    MoRBaseModelOutputWithPast,
    MoRCausalLMOutputWithPast,
)

logger = logging.get_logger(__name__)
ALL_LAYERNORM_LAYERS.append(LlamaRMSNorm)

class ViTConfig(PretrainedConfig):
    model_type = "vit_mor"
    
    def __init__(
        self,
        image_size=224,
        patch_size=16,
        num_channels=3,
        num_labels=1000,
        hidden_size=384,  # DeiT-small default
        num_hidden_layers=12,  # DeiT-small default
        num_attention_heads=6,  # DeiT-small default
        intermediate_size=1536,  # DeiT-small default (4*hidden_size)
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        qkv_bias=True,  # Important for compatibility with DeiT
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Vision-specific settings
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_labels = num_labels
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.qkv_bias = qkv_bias
        
        # Computed properties
        self.num_patches = (image_size // patch_size) ** 2
        self.max_position_embeddings = self.num_patches + 1  # +1 for CLS token
        
        # Required by MOR layers
        self.num_key_value_heads = num_attention_heads
        self.vocab_size = num_labels
        self.rms_norm_eps = layer_norm_eps
        self.attention_dropout = attention_probs_dropout_prob
        self.mlp_bias = False
        self.attention_bias = qkv_bias

class ViTEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        image_size, patch_size = config.image_size, config.patch_size
        num_channels, hidden_size = config.num_channels, config.hidden_size
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        
        # Patch embeddings - compatible with DeiT naming
        self.patch_embeddings = nn.Conv2d(
            num_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        
        # CLS token - compatible with DeiT naming
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        
        # Position embeddings - compatible with DeiT naming
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, hidden_size)
        )
        
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, pixel_values):
        batch_size = pixel_values.shape[0]
        
        # Create patch embeddings
        embeddings = self.patch_embeddings(pixel_values)  # (B, hidden_size, H/P, W/P)
        embeddings = embeddings.flatten(2).transpose(1, 2)  # (B, num_patches, hidden_size)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)  # (B, num_patches+1, hidden_size)
        
        # Add position embeddings
        embeddings = embeddings + self.position_embeddings
        embeddings = self.dropout(embeddings)
        
        return embeddings

class ViTAttention(nn.Module):
    """Multi-headed attention for ViT - compatible with DeiT pretrained weights"""
    
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_probs_dropout_prob
        self.is_causal = False  # ViT uses bidirectional attention
        self.hidden_size = config.hidden_size
        
        # DeiT/ViT compatible layer names (no aliases to avoid shared tensors)
        self.query = nn.Linear(config.hidden_size, config.hidden_size, bias=config.qkv_bias)
        self.key = nn.Linear(config.hidden_size, config.hidden_size, bias=config.qkv_bias)
        self.value = nn.Linear(config.hidden_size, config.hidden_size, bias=config.qkv_bias)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        
    # Properties for MoR compatibility (no tensor sharing)
    @property
    def q_proj(self):
        return self.query
    
    @property 
    def k_proj(self):
        return self.key
    
    @property
    def v_proj(self):
        return self.value
    
    @property
    def o_proj(self):
        return self.out
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        batch_size, seq_len, _ = hidden_states.size()
        
        # Create Q, K, V
        query_states = self.query(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.key(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = self.value(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Handle past key values if provided (for MoR compatibility)
        if past_key_value is not None:
            cache_kwargs = {"cache_position": cache_position}
            if "selected_tokens" in kwargs:
                cache_kwargs["selected_tokens"] = kwargs["selected_tokens"]
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        
        # Use Flash Attention if available
        if hasattr(self.config, '_attn_implementation') and self.config._attn_implementation == "flash_attention_2":
            try:
                from flash_attn.flash_attn_interface import flash_attn_func
                attn_output = flash_attn_func(
                    query_states.contiguous(),
                    key_states.contiguous(),
                    value_states.contiguous(),
                    dropout_p=self.attention_dropout if self.training else 0.0,
                    softmax_scale=self.scaling,
                    causal=False,  # ViT is bidirectional
                )
            except ImportError:
                # Fallback to standard attention
                attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) * self.scaling
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
                attn_weights = F.softmax(attn_weights, dim=-1)
                attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
                attn_output = torch.matmul(attn_weights, value_states)
        else:
            # Standard attention
            attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) * self.scaling
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
            attn_output = torch.matmul(attn_weights, value_states)
        
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1).contiguous()
        attn_output = self.out(attn_output)
        
        return attn_output, None

class ViTMLP(nn.Module):
    """MLP for ViT - compatible with DeiT pretrained weights"""
    def __init__(self, config):
        super().__init__()
        # DeiT compatible names (no aliases to avoid shared tensors)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    # Properties for MoR compatibility (no tensor sharing)
    @property
    def gate_proj(self):
        return self.fc1
    
    @property
    def up_proj(self):
        return self.fc1  # Same as gate for ViT
    
    @property
    def down_proj(self):
        return self.fc2
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class ViTLayer(nn.Module):
    """Single ViT Layer - compatible with DeiT pretrained weights"""
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        
        # DeiT compatible layer names (no aliases to avoid shared tensors)
        self.attention = ViTAttention(config, layer_idx)
        self.intermediate = ViTMLP(config)
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
    # Properties for MoR compatibility (no tensor sharing)
    @property
    def self_attn(self):
        return self.attention
    
    @property
    def mlp(self):
        return self.intermediate
    
    @property
    def input_layernorm(self):
        return self.layernorm_before
    
    @property
    def post_attention_layernorm(self):
        return self.layernorm_after
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        
        # Pre-norm like ViT
        residual = hidden_states
        hidden_states = self.layernorm_before(hidden_states)
        
        # Self Attention
        hidden_states, self_attn_weights = self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        
        # MLP
        residual = hidden_states
        hidden_states = self.layernorm_after(hidden_states)
        hidden_states = self.intermediate(hidden_states)
        hidden_states = residual + hidden_states
        
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
            
        return outputs

# Alias for MoR compatibility (no tensor sharing)
ViTDecoderLayer = ViTLayer

class MoRViTModel(PreTrainedModel):
    """ViT model adapted for MOR with pretrained weight loading support"""
    
    config_class = ViTConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        # Main ViT components - DeiT compatible names (no aliases to avoid shared tensors)
        self.embeddings = ViTEmbeddings(config)
        self.encoder = nn.ModuleList([
            ViTLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        ])
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        self.gradient_checkpointing = False
        from torch.utils.checkpoint import checkpoint
        self._gradient_checkpointing_func = lambda func, *args: checkpoint(func, *args, use_reentrant=False)
        
        # Initialize weights
        self.post_init()
        
    # Properties for MoR compatibility (no tensor sharing)
    @property
    def layers(self):
        return self.encoder
    
    @property
    def norm(self):
        return self.layernorm
        
    def _load_pretrained_weights(self, pretrained_model_name_or_path):
        """Load pretrained weights from DeiT model"""
        from transformers import ViTModel
        pretrained_model = ViTModel.from_pretrained(pretrained_model_name_or_path)
        
        # Weight mapping from DeiT to our model
        # weight_map = {
        #     # Embeddings
        #     'vit.embeddings.cls_token': 'embeddings.cls_token',
        #     'vit.embeddings.position_embeddings': 'embeddings.position_embeddings', 
        #     'vit.embeddings.patch_embeddings.projection.weight': 'embeddings.patch_embeddings.weight',
        #     'vit.embeddings.patch_embeddings.projection.bias': 'embeddings.patch_embeddings.bias',
            
        #     # Encoder layers
        #     'vit.encoder.layer.{}.attention.attention.query.weight': 'encoder.{}.attention.query.weight',
        #     'vit.encoder.layer.{}.attention.attention.query.bias': 'encoder.{}.attention.query.bias',
        #     'vit.encoder.layer.{}.attention.attention.key.weight': 'encoder.{}.attention.key.weight',
        #     'vit.encoder.layer.{}.attention.attention.key.bias': 'encoder.{}.attention.key.bias',
        #     'vit.encoder.layer.{}.attention.attention.value.weight': 'encoder.{}.attention.value.weight',
        #     'vit.encoder.layer.{}.attention.attention.value.bias': 'encoder.{}.attention.value.bias',
        #     'vit.encoder.layer.{}.attention.output.dense.weight': 'encoder.{}.attention.out.weight',
        #     'vit.encoder.layer.{}.attention.output.dense.bias': 'encoder.{}.attention.out.bias',
        #     'vit.encoder.layer.{}.layernorm_before.weight': 'encoder.{}.layernorm_before.weight',
        #     'vit.encoder.layer.{}.layernorm_before.bias': 'encoder.{}.layernorm_before.bias',
        #     'vit.encoder.layer.{}.layernorm_after.weight': 'encoder.{}.layernorm_after.weight',
        #     'vit.encoder.layer.{}.layernorm_after.bias': 'encoder.{}.layernorm_after.bias',
        #     'vit.encoder.layer.{}.intermediate.dense.weight': 'encoder.{}.intermediate.fc1.weight',
        #     'vit.encoder.layer.{}.intermediate.dense.bias': 'encoder.{}.intermediate.fc1.bias',
        #     'vit.encoder.layer.{}.output.dense.weight': 'encoder.{}.intermediate.fc2.weight',
        #     'vit.encoder.layer.{}.output.dense.bias': 'encoder.{}.intermediate.fc2.bias',
            
        #     # Final layer norm
        #     'vit.layernorm.weight': 'layernorm.weight',
        #     'vit.layernorm.bias': 'layernorm.bias',
        # }
        weight_map = {
            # Embeddings
            'embeddings.cls_token': 'embeddings.cls_token',
            'embeddings.position_embeddings': 'embeddings.position_embeddings',
            'embeddings.patch_embeddings.projection.weight': 'embeddings.patch_embeddings.weight',
            'embeddings.patch_embeddings.projection.bias': 'embeddings.patch_embeddings.bias',
            
            # Encoder layers  
            'encoder.layer.{}.attention.attention.query.weight': 'encoder.{}.attention.query.weight',
            'encoder.layer.{}.attention.attention.query.bias': 'encoder.{}.attention.query.bias',
            'encoder.layer.{}.attention.attention.key.weight': 'encoder.{}.attention.key.weight',
            'encoder.layer.{}.attention.attention.key.bias': 'encoder.{}.attention.key.bias',
            'encoder.layer.{}.attention.attention.value.weight': 'encoder.{}.attention.value.weight',
            'encoder.layer.{}.attention.attention.value.bias': 'encoder.{}.attention.value.bias',
            'encoder.layer.{}.attention.output.dense.weight': 'encoder.{}.attention.out.weight',
            'encoder.layer.{}.attention.output.dense.bias': 'encoder.{}.attention.out.bias',
            'encoder.layer.{}.layernorm_before.weight': 'encoder.{}.layernorm_before.weight',
            'encoder.layer.{}.layernorm_before.bias': 'encoder.{}.layernorm_before.bias',
            'encoder.layer.{}.layernorm_after.weight': 'encoder.{}.layernorm_after.weight', 
            'encoder.layer.{}.layernorm_after.bias': 'encoder.{}.layernorm_after.bias',
            'encoder.layer.{}.intermediate.dense.weight': 'encoder.{}.intermediate.fc1.weight',
            'encoder.layer.{}.intermediate.dense.bias': 'encoder.{}.intermediate.fc1.bias',
            'encoder.layer.{}.output.dense.weight': 'encoder.{}.intermediate.fc2.weight',
            'encoder.layer.{}.output.dense.bias': 'encoder.{}.intermediate.fc2.bias',
            
            # Final layer norm
            'layernorm.weight': 'layernorm.weight',
            'layernorm.bias': 'layernorm.bias',
        }
        
        # Copy weights
        pretrained_dict = pretrained_model.state_dict()
        model_dict = self.state_dict()
        
        # Simple direct mapping for most weights
        for pretrained_key, model_key in weight_map.items():
            if '{' in pretrained_key:  # Layer-specific weights
                for layer_idx in range(self.config.num_hidden_layers):
                    pretrained_key_formatted = pretrained_key.format(layer_idx)
                    model_key_formatted = model_key.format(layer_idx)
                    if pretrained_key_formatted in pretrained_dict and model_key_formatted in model_dict:
                        model_dict[model_key_formatted] = pretrained_dict[pretrained_key_formatted]
            else:  # Global weights
                if pretrained_key in pretrained_dict and model_key in model_dict:
                    model_dict[model_key] = pretrained_dict[pretrained_key]
        
        self.load_state_dict(model_dict, strict=False)
        # After loading, verify some key weights
        # matched_keys = []
        # for pretrained_key, model_key in weight_map.items():
        #     if '{' not in pretrained_key and pretrained_key in pretrained_dict and model_key in model_dict:
        #         matched_keys.append((pretrained_key, model_key))

        # print(f"Successfully matched {len(matched_keys)} weight pairs")
        # if len(matched_keys) < 5:  # Should have at least embeddings + layernorm
        #     print("WARNING: Very few weights were successfully loaded!")

    def forward(
        self,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_items_in_batch: Optional[int] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
     ) -> Union[Tuple, MoRBaseModelOutputWithPast]:
        
        output_attentions = output_attentions if output_attentions is not None else False
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False
        use_cache = use_cache if use_cache is not None else False
        return_dict = return_dict if return_dict is not None else True
        
        if inputs_embeds is None:
            inputs_embeds = self.embeddings(pixel_values)
            
        if use_cache and past_key_values is None:
            if hasattr(self.config, "kv_sharing") and self.config.kv_sharing is not None:
                kwargs = self.config.kv_sharing
                past_key_values = RecursiveDynamicCache(kwargs["base_depth"], kwargs["num_recursion"], kwargs["sharing"], kwargs["update_cache"])
            else:
                past_key_values = DynamicCache()
                
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
            
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        
        hidden_states = inputs_embeds
        
        # Encoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        
        # MOR tracking variables
        prev_selected_tokens = None
        sampling_loss = torch.tensor(0.0, device=hidden_states.device)
        sampling_acc_list = []
        sampling_topk_acc_list = []
        uniformity = None
        dead_token_seq = None
        balancing_loss = torch.tensor(0.0, device=hidden_states.device)
        balancing_ratio = torch.tensor(0.0, device=hidden_states.device)
        router_z_loss = torch.tensor(0.0, device=hidden_states.device)
        
        for decoder_layer in self.encoder: 
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
                
            # Use checkpoint only for pure ViT layers (no MOR routing)
            if self.gradient_checkpointing and self.training and not getattr(decoder_layer, "mor", False):
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    None,
                )
            else:
                if hasattr(decoder_layer, "mor") and decoder_layer.mor:
                    layer_outputs = decoder_layer(
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_values,
                        output_attentions=output_attentions,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=None,
                        prev_selected_tokens=prev_selected_tokens,
                        num_items_in_batch=num_items_in_batch,
                        **flash_attn_kwargs,
                    )
                    
                    # Handle MOR outputs
                    if hasattr(decoder_layer, 'mor_type'):
                        if decoder_layer.mor_type == "expert":
                            prev_selected_tokens = layer_outputs.selected_tokens
                            if layer_outputs.sampling_loss is not None:
                                sampling_loss += layer_outputs.sampling_loss
                            if layer_outputs.sampling_acc is not None:
                                sampling_acc_list.append(layer_outputs.sampling_acc)
                            if layer_outputs.sampling_topk_acc is not None:
                                sampling_topk_acc_list.append(layer_outputs.sampling_topk_acc)
                            if layer_outputs.router_z_loss is not None:
                                router_z_loss += layer_outputs.router_z_loss
                                
                        elif decoder_layer.mor_type == "token":
                            if layer_outputs.balancing_loss is not None:
                                balancing_loss = layer_outputs.balancing_loss
                            if layer_outputs.balancing_ratio is not None:
                                balancing_ratio = layer_outputs.balancing_ratio
                            if layer_outputs.router_z_loss is not None:
                                router_z_loss = layer_outputs.router_z_loss
                else:
                    layer_outputs = decoder_layer(
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_values,
                        output_attentions=output_attentions,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=None,
                        **flash_attn_kwargs,
                    )
                    
            hidden_states = layer_outputs[0]
            
            if output_attentions:
                all_self_attns += (layer_outputs[1],)
                
        hidden_states = self.layernorm(hidden_states)
        
        # Add hidden states from the last layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
            
        output = MoRBaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            sampling_loss=sampling_loss,
            sampling_acc=sum(sampling_acc_list)/len(sampling_acc_list) if len(sampling_acc_list) > 0 else torch.tensor(0.0, device=hidden_states.device),
            sampling_topk_acc=sum(sampling_topk_acc_list)/len(sampling_topk_acc_list) if len(sampling_topk_acc_list) > 0 else torch.tensor(0.0, device=hidden_states.device),
            uniformity=uniformity,
            dead_token_seq=dead_token_seq,
            balancing_loss=balancing_loss,
            balancing_ratio=balancing_ratio,
            router_z_loss=router_z_loss,
        )
        return output if return_dict else output.to_tuple()

class MoRViTForImageClassification(PreTrainedModel):
    """ViT for Image Classification with MoR support and pretrained weight loading"""
    config_class = ViTConfig
    _keys_to_ignore_on_save = None
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.model = MoRViTModel(config)
        self.num_labels = config.num_labels
        
        # Classification head
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        # Initialize weights
        self.post_init()
        
        # Indicate support for gradient checkpointing
        self.supports_gradient_checkpointing = True
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, test=False, **kwargs):
        """Load from pretrained DeiT model"""
        # Handle config loading
        if "config" not in kwargs:
            # Load DeiT config and adapt for our model
            from transformers import ViTConfig as HFViTConfig
            hf_config = HFViTConfig.from_pretrained(pretrained_model_name_or_path)
            
            # Create our config with the same architecture
            config = ViTConfig(
                image_size=hf_config.image_size,
                patch_size=hf_config.patch_size,
                num_channels=3,
                num_labels=kwargs.get('num_labels', hf_config.num_labels),
                hidden_size=hf_config.hidden_size,
                num_hidden_layers=hf_config.num_hidden_layers,
                num_attention_heads=hf_config.num_attention_heads,
                intermediate_size=hf_config.intermediate_size,
                hidden_act=hf_config.hidden_act,
                hidden_dropout_prob=hf_config.hidden_dropout_prob,
                attention_probs_dropout_prob=hf_config.attention_probs_dropout_prob,
                initializer_range=hf_config.initializer_range,
                layer_norm_eps=hf_config.layer_norm_eps,
                qkv_bias=getattr(hf_config, 'qkv_bias', True),
            )
            kwargs['config'] = config
        
        # Create model instance
        model = cls(kwargs['config'])
        
        # Load pretrained weights
        if not kwargs.get('ignore_pretrained_weights', False) and test!=True:
            model._load_pretrained_weights(pretrained_model_name_or_path)
            
        return model
    
    def _load_pretrained_weights(self, pretrained_model_name_or_path):
        """Load weights from pretrained ViT/DeiT model"""
        from transformers import ViTForImageClassification
        
        try:
            pretrained_model = ViTForImageClassification.from_pretrained(
                pretrained_model_name_or_path, 
                num_labels=self.config.num_labels,
                ignore_mismatched_sizes=False
            )

            
            # Load backbone weights
            self.model._load_pretrained_weights(pretrained_model_name_or_path)
            
            # Load classifier if compatible
            if hasattr(pretrained_model, 'classifier') and pretrained_model.classifier.out_features == self.num_labels:
                self.classifier.weight.data = pretrained_model.classifier.weight.data.clone()
                self.classifier.bias.data = pretrained_model.classifier.bias.data.clone()
            
            print(f"Successfully loaded pretrained weights from {pretrained_model_name_or_path}")
            
        except Exception as e:
            print(f"Warning: Could not load some pretrained weights: {e}")
            print("Model will use randomly initialized weights for some components.")
    
    def gradient_checkpointing_enable(self, **kwargs):
        """Hook called by Trainer to enable gradient checkpointing."""
        self.model.gradient_checkpointing = True
    
    def gradient_checkpointing_disable(self):
        """Hook called by Trainer to disable gradient checkpointing."""
        self.model.gradient_checkpointing = False
    
    def forward(
         self,
         pixel_values: torch.FloatTensor = None,
         attention_mask: Optional[torch.Tensor] = None,
         position_ids: Optional[torch.LongTensor] = None,
         past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
         inputs_embeds: Optional[torch.FloatTensor] = None,
         labels: Optional[torch.LongTensor] = None,
         use_cache: Optional[bool] = None,
         output_attentions: Optional[bool] = None,
         output_hidden_states: Optional[bool] = None,
         return_dict: Optional[bool] = None,
         cache_position: Optional[torch.LongTensor] = None,
         num_items_in_batch: Optional[int] = None,
         **kwargs,
     ) -> Union[Tuple, MoRCausalLMOutputWithPast]:
        
        outputs = self.model(
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            num_items_in_batch=num_items_in_batch,
            **kwargs
        )
        
        # Use CLS token for classification (first token)
        cls_out = outputs.last_hidden_state[:, 0]
        logits = self.classifier(cls_out)
        
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
            
        return MoRCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            sampling_loss=outputs.sampling_loss,
            sampling_acc=outputs.sampling_acc,
            sampling_topk_acc=outputs.sampling_topk_acc,
            uniformity=outputs.uniformity,
            dead_token_seq=outputs.dead_token_seq,
            balancing_loss=outputs.balancing_loss,
            balancing_ratio=outputs.balancing_ratio,
            router_z_loss=outputs.router_z_loss,
        )
        
    def transform_layer_to_mor_expert(self, cfg):
        """Transform layers to MoR expert choice routing"""
        from model.mor_model.expert_choice_router import MoRLlamaDecoderLayer
        
        capacity = [float(cap) for cap in cfg.mor.capacity.split(',')]
        if "cap_warmup_step" in cfg.mor.expert and cfg.mor.expert.cap_warmup_step is not None:
            cap_warmup_step = cfg.mor.expert.cap_warmup_step
        else:
            cap_warmup_step = cfg.num_warmup_steps * cfg.gradient_accumulation_steps
        
        sharing = cfg.recursive.sharing
        num_recursion = cfg.recursive.num_recursion 
        num_hidden_layers = len(self.model.encoder)
        
        if sharing == "cycle":
            base_depth = num_hidden_layers // num_recursion
            self.model.encoder = nn.ModuleList([
                MoRLlamaDecoderLayer(self.config, nn.ModuleList([self.model.encoder[layer_idx + recur_idx * base_depth] for layer_idx in range(base_depth)]), 
                                   cfg, capacity[recur_idx], cap_warmup_step,) 
                for recur_idx in range(num_recursion)
            ])
        elif sharing == "middle_cycle":
            base_depth = (num_hidden_layers - 2) // num_recursion
            self.model.encoder = nn.ModuleList(
                [self.model.encoder[0]] + 
                [MoRLlamaDecoderLayer(self.config, nn.ModuleList([self.model.encoder[1 + layer_idx + recur_idx * base_depth] for layer_idx in range(base_depth)]), 
                                    cfg, capacity[recur_idx], cap_warmup_step,)
                 for recur_idx in range(num_recursion)] +
                [self.model.encoder[-1]]
            )
            
    def transform_layer_to_mor_token(self, cfg):
        """Transform layers to MoR token choice routing"""
        from model.mor_model.token_choice_router import MoRLlamaDecoderLayer
        
        bal_warmup_step = 0
        if "bal_warmup_step" in cfg.mor.token and cfg.mor.token.bal_warmup_step > 0:
            bal_warmup_step = cfg.mor.token.bal_warmup_step * cfg.gradient_accumulation_steps
        
        sharing = cfg.recursive.sharing
        num_recursion = cfg.recursive.num_recursion 
        num_hidden_layers = len(self.model.encoder)
        
        if sharing == "cycle":
            base_depth = num_hidden_layers // num_recursion
            self.model.encoder = MoRLlamaDecoderLayer(
                self.config,
                nn.ModuleList([nn.ModuleList([self.model.encoder[layer_idx + recur_idx * base_depth] for layer_idx in range(base_depth)]) for recur_idx in range(num_recursion)]),
                cfg,
                bal_warmup_step,
            )
        elif sharing == "middle_cycle":
            base_depth = (num_hidden_layers - 2) // num_recursion
            self.model.encoder = nn.ModuleList(
                [self.model.encoder[0]] + 
                [MoRLlamaDecoderLayer(
                    self.config,
                    nn.ModuleList([nn.ModuleList([self.model.encoder[1 + layer_idx + recur_idx * base_depth] for layer_idx in range(base_depth)]) for recur_idx in range(num_recursion)]),
                    cfg,
                    bal_warmup_step,
                ),] + 
                [self.model.encoder[-1]]
            )
            
    def set_kv_sharing_config(self, cfg):
        """Set KV sharing configuration for MoR"""
        if cfg.kv_sharing.sharing in ["cycle", "sequence"]:
            base_depth = self.config.num_hidden_layers // cfg.kv_sharing.num_recursion
        elif cfg.kv_sharing.sharing in ["middle_cycle"]:
            base_depth = (self.config.num_hidden_layers - 2) // cfg.kv_sharing.num_recursion
        
        if "kv_sharing" in cfg: 
            kwargs = {
                "enable": cfg.kv_sharing.enable,
                "base_depth": base_depth,
                "num_recursion": cfg.kv_sharing.num_recursion,
                "sharing": cfg.kv_sharing.sharing,
                "update_cache": cfg.kv_sharing.update_cache if "update_cache" in cfg.kv_sharing else False,
            } 
            self.model.config.kv_sharing = kwargs
        else:
            self.model.config.kv_sharing = None
