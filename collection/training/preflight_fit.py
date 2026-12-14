def _apply_checkpointing(model):
    """Apply non-reentrant activation checkpointing to transformer blocks."""
    try:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )
        from ditcarbon.training.model_builder import transformer_block_classes

        blocks = set(transformer_block_classes())
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=lambda module: checkpoint_wrapper(
                module,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            ),
            check_fn=lambda module: isinstance(module, tuple(blocks)),
        )
    except Exception as error:
        raise RuntimeError("failed to apply activation checkpointing") from error
