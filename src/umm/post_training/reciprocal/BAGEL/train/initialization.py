"""Stream pretrained tensors into native FSDP units without full CPU replicas."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.distributed as dist

from ...config import MethodConfig
from ..modeling.bagel.modeling_utils import PositionEmbedding
from .fsdp_utils import fsdp_wrapper, fsdp_ema_setup


NEW_PARAMETERS = ('semantic_time_embedder.', 'semantic_head.', 'g2u_predictor.')
POSITION_PARAMETERS = {'latent_pos_embed.pos_embed', 'vit_pos_embed.pos_embed'}


class CheckpointMaterializer:
    """FSDP param_init_fn; only global rank zero maps the safetensors file.

    Parameters are allocated on the local GPU per wrapping unit. FSDP then
    broadcasts and shards them, including both HYBRID_SHARD mesh dimensions.
    Nonpersistent buffers retain their constructor values.
    """

    def __init__(self, model, checkpoint=None, *, empty=False):
        self.model = model
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.empty = empty
        self.names = {id(module): name for name, module in model.named_modules()}
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.seed = torch.initial_seed()
        self.stack = ExitStack()
        self.reader = None
        self.keys = set()
        self.initialized = set()

    def __enter__(self):
        error = None
        if dist.get_rank() == 0 and not self.empty:
            try:
                metadata = self.checkpoint.parent / 'reciprocal_config.json'
                if metadata.is_file():
                    saved = MethodConfig.from_checkpoint(json.loads(metadata.read_text())['method'])
                    for key in ('predictor_width', 'predictor_depth', 'predictor_heads', 'target_layers'):
                        if getattr(saved, key) != getattr(self.model.method, key):
                            raise ValueError(f"Checkpoint {key}={getattr(saved, key)!r} differs from the configured {getattr(self.model.method, key)!r}; use matching settings or original BAGEL weights")
                self.reader = self.stack.enter_context(safe_open(str(self.checkpoint), framework='pt', device='cpu'))
                self.keys = set(self.reader.keys())
                expected = self.model.state_dict()
                unexpected = self.keys - expected.keys()
                missing = set(expected) - self.keys - POSITION_PARAMETERS
                if not metadata.is_file():
                    missing = {key for key in missing if not key.startswith(NEW_PARAMETERS)}
                if missing or unexpected:
                    raise ValueError(f"BAGEL checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
                for key in self.keys - POSITION_PARAMETERS:
                    if tuple(self.reader.get_slice(key).get_shape()) != tuple(expected[key].shape):
                        raise ValueError(f"Checkpoint shape mismatch for {key}: {self.reader.get_slice(key).get_shape()} versus {list(expected[key].shape)}")
                for key, buffer in self.model.named_buffers():
                    if buffer.is_meta and key not in self.keys:
                        raise ValueError(f"Buffer {key} has no constructor/checkpoint value")
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        status = [error]
        dist.broadcast_object_list(status, src=0)
        if status[0]:
            self.stack.close()
            raise ValueError(status[0])
        return self

    def __exit__(self, *args):
        self.stack.close()

    @torch.no_grad()
    def __call__(self, module):
        if id(module) in self.initialized:
            return
        self.initialized.add(id(module))
        prefix = self.names[id(module)]
        parameters = list(module.named_parameters(recurse=False))
        for name, parameter in parameters:
            if parameter.is_meta:
                module._parameters[name] = nn.Parameter(
                    torch.empty(parameter.shape, device=self.device, dtype=parameter.dtype),
                    requires_grad=parameter.requires_grad)
        # Buffers are not put on meta by init_empty_weights(include_buffers=False).
        # Broadcast them globally as well: FSDP marks buffers synced after the
        # first HYBRID_SHARD group, before the second mesh dimension is synced.
        for name, buffer in list(module.named_buffers(recurse=False)):
            key = f'{prefix}.{name}' if prefix else name
            value = (torch.empty(buffer.shape, device=self.device, dtype=buffer.dtype)
                     if buffer.is_meta else buffer.to(self.device))
            if dist.get_rank() == 0 and not self.empty and key in self.keys:
                value.copy_(self.reader.get_tensor(key))
            if not self.empty:
                dist.broadcast(value, src=0)
            module._buffers[name] = value
        if dist.get_rank() != 0 or self.empty or not parameters:
            return
        if isinstance(module, PositionEmbedding):
            module._init_weights()  # Native sin/cos regeneration for current resolution.
            return
        names = [f'{prefix}.{name}' if prefix else name for name, _ in parameters]
        if any(key not in self.keys for key in names):
            # Newly added heads need identical initialization for model and EMA,
            # even if the source model/EMA files differ and are read separately.
            seed = (self.seed + int.from_bytes(hashlib.sha256(prefix.encode()).digest()[:8], 'little')) % (2**63 - 1)
            with torch.random.fork_rng(devices=[self.device.index]):
                torch.cuda.manual_seed(seed)
                module.reset_parameters()
        for name, _ in parameters:
            key = f'{prefix}.{name}' if prefix else name
            if key in self.keys:
                module._parameters[name].copy_(self.reader.get_tensor(key))
        if prefix == 'semantic_head' and 'semantic_head.weight' not in self.keys:
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)


@torch.no_grad()
def copy_sharded_model(ema, model):
    source = dict(model.named_parameters())
    target = dict(ema.named_parameters())
    if source.keys() != target.keys():
        raise ValueError('Model and EMA FSDP parameter layouts differ')
    for name, value in target.items():
        if value.shape != source[name].shape:
            raise ValueError(f'Model and EMA shard shapes differ: {name}')
        value.copy_(source[name])
    source_buffers = dict(model.named_buffers())
    for name, value in ema.named_buffers():
        value.copy_(source_buffers[name])


def initialize_fsdp_models(model, ema_model, resume_from, config, logger, *, from_ema=False):
    """Wrap a pair of meta BAGEL models, preserving native raw/EMA semantics."""
    root = Path(resume_from)
    sources = [None, None, None]
    if dist.get_rank() == 0:
        model_file = root / ('ema.safetensors' if from_ema else 'model.safetensors')
        ema_file = root / 'ema.safetensors'
        if not ema_file.is_file():
            ema_file = model_file
        sources = [str(model_file), str(ema_file), model_file.resolve() == ema_file.resolve()]
    # Only rank zero needs checkpoint file access; all ranks must select the
    # same EMA branch even when checkpoint files are not mounted on other nodes.
    dist.broadcast_object_list(sources, src=0)
    model_file, ema_file, same_source = sources
    logger.info(f'Streaming rank-zero initialization from {model_file}; no full CPU model replicas.')
    with CheckpointMaterializer(model, model_file) as materializer:
        model = fsdp_wrapper(model, config, param_init_fn=materializer)
    if same_source:
        with CheckpointMaterializer(ema_model, empty=True) as materializer:
            ema_model = fsdp_ema_setup(ema_model, config, param_init_fn=materializer, sync_module_states=False)
        copy_sharded_model(ema_model, model)
        logger.info('Initialized EMA by copying local FSDP shards.')
    else:
        with CheckpointMaterializer(ema_model, ema_file) as materializer:
            ema_model = fsdp_ema_setup(ema_model, config, param_init_fn=materializer)
        logger.info(f'Restored independent EMA weights from {ema_file}.')
    return model, ema_model
