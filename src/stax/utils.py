import time
from functools import lru_cache
from types import TracebackType
from typing import Any, Optional, Type

import jax
import jax.experimental.multihost_utils as multihost_utils
import jax.numpy as jnp
from jax import Array
from jax._src.pjit import JitWrapped
from jax.stages import Compiled
from jaxtyping import PRNGKeyArray, PyTree
from orbax.checkpoint._src.multihost import multihost as ocp_multihost

from stax.logger import staxLogger as logger

from .multihost_utils import process_allgather_over_mesh


class Tracker:
    """Context manager for tracking execution time and JAX profiler traces."""

    def __init__(self, timer: Optional[bool] = False, trace: Optional[str] = None):
        """Initialize the Tracker.

        Args:
            timer: Whether to track execution time. Defaults to False.
            trace: Path to save JAX profiler trace, recorded on rank 0 only. If None, tracing is disabled. Defaults to None.

        """
        self.timer = timer
        self.trace = trace if (get_rank() == 0) else None
        self.profiling = False
        self.data: dict[str, float] = {}
        self.start: float = 0.0
        self.stop: float = 0.0

    def __enter__(self) -> "Tracker":
        """Start tracking time and/or JAX trace.

        Returns:
            The tracker instance.

        """
        if self.timer:
            self.start = time.perf_counter()
        if self.trace:
            jax.profiler.start_trace(self.trace)

        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Stop tracking time and/or JAX trace.

        Args:
            exc_type: The exception type.
            exc_val: The exception value.
            exc_tb: The traceback.

        """
        if self.timer:
            self.stop = time.perf_counter()
            self.data["time"] = self.stop - self.start

        if self.trace:
            jax.profiler.stop_trace()
            logger.info(f"Stopped JAX Profiler trace at {self.trace}")


def convert_to_scalar(x: Any) -> Any:
    """Convert a JAX array to a scalar if it is an array, otherwise return as is.

    Args:
        x: The input value, potentially a JAX Array.

    Returns:
        The scalar value if x was an array, otherwise x.

    """
    return x.item() if isinstance(x, Array) else x


def estimate_compile_stats(compiled_fn: Compiled) -> dict[str, float]:
    """Estimate memory and FLOPs statistics for a compiled JAX function.

    Args:
        compiled_fn: The JAX-compiled function to analyze.

    Returns:
        A dictionary containing estimated memory usage (GB) and FLOPs (in units of 1024**3).

    """
    memory_compiled_stats = compiled_fn.memory_analysis()
    cost_compiled_stats = compiled_fn.cost_analysis()
    stats = dict()

    if memory_compiled_stats is not None:
        total = (
            memory_compiled_stats.temp_size_in_bytes
            + memory_compiled_stats.argument_size_in_bytes
            + memory_compiled_stats.output_size_in_bytes
            - memory_compiled_stats.alias_size_in_bytes
        )

        stats["temp_size_gb"] = memory_compiled_stats.temp_size_in_bytes / (1024**3)
        stats["argument_size_gb"] = memory_compiled_stats.argument_size_in_bytes / (1024**3)
        stats["output_size_gb"] = memory_compiled_stats.output_size_in_bytes / (1024**3)
        stats["total_size_gb"] = total / (1024**3)

    if cost_compiled_stats is not None:
        total_flops_gb = cost_compiled_stats["flops"] / (1024**3)
        stats["total_flops_gb"] = total_flops_gb

    return stats


def is_key(x: jax.Array) -> bool:
    """Check whether x is a raw PRNG key based on its shape and dtype.

    Args:
        x: The JAX array to check.

    Returns:
        True if x is a uint32 array of shape (2,), False otherwise.

    """
    return isinstance(x, jax.Array) and x.ndim == 1 and x.dtype == jnp.uint32 and x.shape[0] == 2


def reshape_batch_key(key: Array, n_keys: int, dim: int = 1) -> Array:
    """Splits each key in a batch of PRNG keys into multiple keys.

    Args:
        key: Batch of random keys with shape (batch, 2).
        n_keys: The number of keys to split each key into.
        dim: The position of the new `n_keys` dim in the output. Defaults to 1.

    Returns:
        An array of keys with shape (batch, n_keys, 2) for the default `dim`.
    """
    # no carry needed
    def split_single_key(_carry: None, key: PRNGKeyArray) -> tuple[None, PRNGKeyArray]:
        return None, reshape_key_into_array(key, n_keys)

    assert key.ndim >= 2, "Key must have at least a batch dim"
    _, key = jax.lax.scan(
        split_single_key,
        None,
        key,
    )
    key = jnp.moveaxis(key, 1, dim)
    return key


def reshape_key_into_array(key: PRNGKeyArray, num_keys: int) -> Array:
    """Splits a JAX PRNGKey into multiple keys and ensures it has a 2D shape.

    Args:
        key: The source random key.
        num_keys: The number of keys to split into.

    Returns:
        An array of keys with shape (num_keys, 2).

    """
    if num_keys == 1:
        return key.reshape(1, 2)
    keys = jnp.array(jax.random.split(key, num_keys))
    return keys


def get_perf_func(trace_path, func: JitWrapped, *args, **kwargs) -> dict[str, PyTree]:
    """Profiles the performance of a JAX function, logging memory usage and execution time.

    Args:
        trace_path: Path to save JAX profiler trace, recorded on rank 0 only. If None, tracing is disabled.
        func: The jitted JAX function to profile.
        *args: Positional arguments to pass to the function.
        **kwargs: Keyword arguments to pass to the function.

    Returns:
        The output of the function.

    """
    compiled_fn = func.lower(*args, **kwargs).compile()
    trace_path = trace_path if get_rank() == 0 else None

    def run(*args, **kwargs):
        out = compiled_fn(*args, **kwargs)  # warmup
        out = jax.tree.map(lambda x: x.block_until_ready(), out)
        return out

    run(*args, **kwargs)  # warmup
    with Tracker(timer=True, trace=trace_path) as t:
        out = run(*args, **kwargs)

    time_s = t.data.get("time", 0.0)
    stats = estimate_compile_stats(compiled_fn)
    total_flops_tb = stats.get("total_flops_gb", 0.0) / 1024
    tflops_per_s = (total_flops_tb / time_s) if time_s > 0 else 0.0

    report = (
        "\n"
        "================= Profile Report =================\n"
        "Memory Usage:\n"
        f"\tTemp:      {stats.get('temp_size_gb', 0):>12,.4f} GB\n"
        f"\tArgument:  {stats.get('argument_size_gb', 0):>12,.4f} GB\n"
        f"\tOutput:    {stats.get('output_size_gb', 0):>12,.4f} GB\n"
        f"\tTotal:     {stats.get('total_size_gb', 0):>12,.4f} GB\n"
        "\n"
        "Performance:\n"
        f"\tFLOPs:     {total_flops_tb:>12,.4f} TFLOPs\n"
        f"\tTime:      {time_s:>12,.4f} s\n"
        f"\tFLOPs/s:   {tflops_per_s:>12,.4f} TFLOPs/s\n"
        "=================================================="
    )
    logger.info(report)
    return out


@lru_cache
def get_rank() -> int:
    """Returns the index of the current JAX process.

    Raises:
        RuntimeError: If JAX distributed is not initialized.
    """
    if not jax.distributed.is_initialized():
        raise RuntimeError("JAX distributed environment is not initialized. Call init_distributed_jax() first.")
    return jax.process_index()


def init_distributed_jax():
    """Initializes JAX distributed environment."""
    if jax.distributed.is_initialized():
        logger.warning("JAX distributed is already initialized")
        return

    jax.distributed.initialize()

    logger.info(f"Current process RANK: {jax.process_index()}")
    process_count = jax.process_count()
    local_devices = len(jax.local_devices())
    logger.info(f"JAX distributed initialized with {process_count} processes with {local_devices} per host.")
    all_devices = jax.devices()
    logger.info("Devices:")
    for dev in all_devices:
        logger.info(f"\tDevice ID: {dev.id}, Platform: {dev.platform}, Kind: {dev.device_kind}")
    multihost_utils.sync_global_devices("init_distributed_jax")
    ocp_multihost.initialize_runtime_to_distributed_ids()
    return


def metrics_all_reduce(metrics: PyTree, mesh: jax.sharding.Mesh | None = None) -> PyTree:
    """All reduces metrics across hosts by averaging.

    Args:
        metrics: Pytree of metric values.
        mesh: Mesh with axes ('processes', 'local_devices') covering the participating processes.
            If None, all processes are used.

    Returns:
        A pytree matching metrics where the leaves are Python scalars.
    """
    gathered_vals = jax.tree.map(
        lambda x: process_allgather_over_mesh(jnp.array(x), tiled=True, mesh=mesh).mean(), metrics
    )
    return jax.tree.map(lambda x: x.item(), gathered_vals)


def get_memory() -> tuple[float, float]:
    """
    Get the min and max peak memory usage across this host's local devices in GB.

    Returns:
        A tuple of the minimum and maximum peak memory usage in GB.
    """
    mem = [device.memory_stats() for device in jax.local_devices()]
    max_memory = max([stat["peak_bytes_in_use"] / (1024**3) for stat in mem])
    min_memory = min([stat["peak_bytes_in_use"] / (1024**3) for stat in mem])
    return (min_memory, max_memory)
