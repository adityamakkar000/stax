from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import optax
from jax.sharding import NamedSharding
from jaxtyping import Array, PyTree

from stax.logger import staxLogger as logger
from stax.model_module import modelBase
from stax.sharding import DataShardings, Shardings

from .utils import (
    Batch,
    Epilogue,
    Metrics,
    OptState,
    Params,
    PredictFn,
    SingleStepFn,
    StepFn,
    TrainFn,
    ValFn,
    merge_microbatches,
    process_aux,
    split_microbatches,
)


def default_epilogue(metrics: Metrics, params: Params, opt_state: OptState, **_: Any) -> Dict[str, Any]:
    return {"metrics": metrics, "params": params, "opt_state": opt_state}


def train_step(
    step_fn: SingleStepFn,
    tx: optax.GradientTransformation,
    params: Params,
    opt_state: OptState,
    batch: Batch,
    grad_steps: int = 1,
    reduce_fn: Callable[[int | Array, Batch], int | Array] = lambda s, b: s + 1,
    has_aux: bool = True,
    offload_opt_state: Optional[PyTree[NamedSharding]] = None,
    epilogue: Epilogue = default_epilogue,
    loss_kwargs: Dict[str, Any] = {},
) -> Dict[str, Any]:
    """
    Performs a training step, including gradient calculation and parameter updates.
    Supports gradient accumulation via `grad_steps`.

    Args:
        step_fn: The function computing loss/metrics for a single micro-batch.
        tx: The Optax gradient transformation (optimizer).
        params: Current model parameters.
        opt_state: Current optimizer state.
        batch: The input batch, split into `grad_steps` micro-batches along the leading dim.
        grad_steps: Number of gradient accumulation steps (micro-batches).
        reduce_fn: Maps (running denominator, micro-batch) to the updated denominator, starting from 0.
            The summed gradients and metrics are divided by the final value. The default counts
            micro-batches; override it when the work per micro-batch varies (e.g. non-padding tokens).
        has_aux: Whether step_fn returns (loss, metrics) rather than just the loss.
        offload_opt_state: Optional shardings that an offloaded optimizer state is moved to
            before the update (i.e. back into device memory).
        epilogue: Called as `epilogue(metrics=..., params=..., opt_state=..., **loss_kwargs)` with the
            final averaged metrics and the updated params and optimizer state. Its return value is
            the step's output, e.g. to post-process metrics or to update extra state such as an EMA
            of the params.
        loss_kwargs: Keyword arguments passed to `step_fn` for every micro-batch (not split) and to
            `epilogue`.

    Returns:
        The output of `epilogue`; by default a dictionary containing 'metrics', 'params', and
        'opt_state'.
    """

    def grad_fn(rolling_grads: tuple[Params, int | Array], batch: Batch) -> Tuple[tuple[Params, int | Array], Metrics]:
        def loss_fn(params: Params, batch: Batch) -> Union[Array, Tuple[Array, PyTree]]:
            with jax.named_scope("fwd_pass"):
                return step_fn(params, batch, train=True, **loss_kwargs) 

        grad_fn_inner = jax.value_and_grad(loss_fn, has_aux=has_aux)
        out, new_grads = grad_fn_inner(params, batch)
        metrics = process_aux(out, has_aux=has_aux)
        grads, rolling_denom = rolling_grads
        grads = jax.tree.map(lambda g, ng: g + ng, grads, new_grads)
        rolling_denom = reduce_fn(rolling_denom, batch)
        return (grads, rolling_denom), metrics

    grads = jax.tree.map(lambda x: jnp.zeros_like(x, dtype=x.dtype), params)

    batch = split_microbatches(batch, grad_steps)
    (grads, rolling_denom), metrics = jax.lax.scan(grad_fn, (grads, 0), batch, length=grad_steps)

    rolling_denom = jnp.maximum(rolling_denom, 1)
    grads = jax.tree.map(lambda x: x / rolling_denom, grads)
    metrics = jax.tree.map(lambda x: x.sum(axis=0) / rolling_denom, metrics)
    if offload_opt_state is not None:
        opt_state = jax.tree.map(
            lambda x, sharding: jax.device_put(x, sharding),
            opt_state,
            offload_opt_state,
        )

    updates, opt_state = tx.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    return epilogue(metrics=metrics, params=params, opt_state=opt_state, **loss_kwargs)


def val_step(
    step_fn: SingleStepFn,
    params: Params,
    batch: Batch,
    val_steps: int = 1,
    reduce_fn: Callable[[int | Array, Batch], int | Array] = lambda s, b: s + 1,
    has_aux: bool = True,
    epilogue: Epilogue = default_epilogue,
    loss_kwargs: Dict[str, Any] = {},
) -> Metrics:
    """
    Performs a validation step over multiple micro-batches.

    Args:
        step_fn: The function computing loss/metrics for a single micro-batch.
        params: Current model parameters.
        batch: The input batch, split into `val_steps` micro-batches along the leading dim.
        val_steps: Number of evaluation steps (micro-batches).
        reduce_fn: Accumulates the normalization denominator per micro-batch
            (same semantics as in `train_step`).
        has_aux: Whether step_fn returns (loss, metrics) rather than just the loss.
        epilogue: Same as in `train_step`, called with `opt_state=None`; the 'metrics' entry of its
            output is returned.
        loss_kwargs: Same as in `train_step`.

    Returns:
        A dictionary of averaged metrics.
    """

    def val_fn(rolling_denom: int | Array, batch: Batch) -> Tuple[int | Array, Metrics]:
        out = step_fn(params, batch, train=False, **loss_kwargs)
        metrics = process_aux(out, has_aux=has_aux)
        rolling_denom = reduce_fn(rolling_denom, batch)
        return rolling_denom, metrics

    rolling_denom, metrics = jax.lax.scan(
        val_fn,
        0,
        split_microbatches(batch, val_steps),
        length=val_steps,
    )
    rolling_denom = jnp.maximum(rolling_denom, 1)
    metrics = jax.tree.map(lambda x: x.sum(axis=0) / rolling_denom, metrics)
    return epilogue(metrics=metrics, params=params, opt_state=None, **loss_kwargs)["metrics"]


def get_steps_fn(
    step_fn: StepFn,
    model: modelBase,
    tx: optax.GradientTransformation,
    shardings: Shardings,
    has_aux: bool = True,
    grad_steps: int = 1,
    reduce_fn: Callable[[int | Array, Batch], int | Array] = lambda s, b: s + 1,
    val_steps: int = 1,
    train_jit_kwargs: dict[str, Any] = {},
    val_jit_kwargs: dict[str, Any] = {},
    epilogue: Epilogue = default_epilogue,
    train_out_shardings: Dict[str, PyTree[NamedSharding]] = {},
) -> Tuple[TrainFn, ValFn]:
    """
    Creates JIT-compiled training and validation functions. No input shardings are given to
    `jax.jit`, so inputs keep the shardings they already have (e.g. from `init_state` and
    `shard_data`), and keyword arguments to train_fn and val_fn are passed through as
    `loss_kwargs`.

    Args:
        step_fn: The step function taking (model, params, batch, train).
        model: The modelBase instance.
        tx: The Optax optimizer.
        shardings: Shardings from `get_sharding`, which also holds the mesh.
        has_aux: Whether step_fn returns (loss, metrics) rather than just the loss.
        grad_steps: Number of gradient accumulation steps (micro-batches) per training batch.
        reduce_fn: Accumulates the normalization denominator per micro-batch, for both training
            and validation (see `train_step`).
        val_steps: Number of micro-batches per validation batch.
        train_jit_kwargs: Additional keyword arguments passed to `jax.jit` for train_fn.
        val_jit_kwargs: Additional keyword arguments passed to `jax.jit` for val_fn.
        epilogue: Builds the step output for both training and validation (see `train_step`).
        train_out_shardings: Shardings of any extra entries `epilogue` returns, merged with the
            shardings of 'metrics', 'params', and 'opt_state'.

    Returns:
        A tuple containing:
        - train_fn: JIT-compiled training function.
        - val_fn: JIT-compiled validation function.
    """
    single_step = partial(step_fn, model)

    train_shardings = {
        "metrics": shardings.metrics_sharding,
        "params": shardings.param_sharding,
        "opt_state": shardings.opt_state_sharding,
        **train_out_shardings,
    }

    offload_opt_state_sharding = None
    if shardings.opt_state_offload:
        offload_opt_state_sharding = jax.tree.map(lambda x: x.with_memory_kind("device"), shardings.opt_state_sharding)

    @partial(
        jax.jit,
        out_shardings=train_shardings,
        **train_jit_kwargs,
    )
    def train_fn(params: Params, opt_state: OptState, batch: Batch, **loss_kwargs: Any) -> Dict[str, Any]:
        logger.info("compiling train step fn ...")
        with jax.named_scope("train_step"):
            out = train_step(
                single_step,
                tx,
                params,
                opt_state,
                batch,
                grad_steps=grad_steps,
                reduce_fn=reduce_fn,
                has_aux=has_aux,
                offload_opt_state=offload_opt_state_sharding,
                epilogue=epilogue,
                loss_kwargs=loss_kwargs,
            )
            return out

    @partial(
        jax.jit,
        out_shardings=shardings.metrics_sharding,
        **val_jit_kwargs,
    )
    def val_fn(params: Params, batch: Batch, **loss_kwargs: Any) -> Metrics:
        logger.info("compiling val fn ...")
        with jax.named_scope("val_step"):
            val_metrics = val_step(
                single_step,
                params,
                batch,
                val_steps=val_steps,
                reduce_fn=reduce_fn,
                has_aux=has_aux,
                epilogue=epilogue,
                loss_kwargs=loss_kwargs,
            )
            return val_metrics

    return train_fn, val_fn  # type: ignore


def get_predict_fn(
    predict_fn: Callable[..., PyTree],
    model: modelBase,
    shardings: Shardings,
    data_shardings: DataShardings,
    out_sharding: PyTree[NamedSharding],
    microbatches: int = 1,
    jit_kwargs: dict[str, Any] = {},
) -> PredictFn:
    """Creates a JIT-compiled prediction function.

    Args:
        predict_fn: The prediction function taking (model, params, batch).
        model: The modelBase instance.
        shardings: Shardings from `get_sharding`.
        data_shardings: DataShardings of the flat batch from `get_data_sharding`.
        out_sharding: Shardings of the merged predictions.
        microbatches: Number of micro-batches the batch is split into and processed sequentially.
        jit_kwargs: Additional keyword arguments passed to `jax.jit`.

    Returns:
        JIT-compiled function taking (params, batch) and returning the predictions, with the
        micro-batches merged back along the leading dim.
    """
    single_predict = partial(predict_fn, model)

    @partial(
        jax.jit,
        in_shardings=(shardings.param_sharding, data_shardings.sharding),
        out_shardings=out_sharding,
        **jit_kwargs,
    )
    def fn(params: Params, batch: Batch) -> PyTree:
        logger.info("compiling predict fn ...")
        with jax.named_scope("predict_step"):
            out = jax.lax.map(lambda mb: single_predict(params, mb), split_microbatches(batch, microbatches))
            return merge_microbatches(out)

    return fn  # type: ignore
