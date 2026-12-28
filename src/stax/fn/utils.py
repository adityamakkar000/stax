from typing import Any, Callable, Dict, Protocol, Tuple, Union

import jax
from einops import rearrange
from jaxtyping import Array, PyTree

Params = PyTree
Batch = PyTree
OptState = PyTree
Metrics = Dict[str, Array]

# StepFn: (model, params, batch, train=True/False, **loss_kwargs) -> Union[loss, (loss, aux)]
StepFn = Callable[..., Union[Array, Tuple[Array, PyTree]]]
# SingleStepFn: (params, batch, train=True/False, **loss_kwargs) -> Union[loss, (loss, aux)]
SingleStepFn = Callable[..., Union[Array, Tuple[Array, PyTree]]]
# Epilogue: (metrics=, params=, opt_state=, **loss_kwargs) -> step output
Epilogue = Callable[..., Dict[str, Any]]


class TrainFn(Protocol):
    def __call__(self, params: Params, opt_state: OptState, batch: Batch, **loss_kwargs: Any) -> Dict[str, Any]:
        """
        Performs a training step, including gradient calculation and parameter updates.

        Args:
            params (Params): Current model parameters.
            opt_state (OptState): Current optimizer state.
            batch (Batch): The input batch.
            **loss_kwargs: Passed to the step function and the epilogue.

        Returns:
            Dict[str, Any]: The epilogue's output; by default updated 'metrics', 'params', and 'opt_state'.
        """
        ...


class ValFn(Protocol):
    def __call__(self, params: Params, batch: Batch, **loss_kwargs: Any) -> Metrics:
        """
        Performs a validation step over batches.

        Args:
            params (Params): Current model parameters.
            batch (Batch): The input batch.
            **loss_kwargs: Passed to the step function and the epilogue.

        Returns:
            Metrics: A dictionary of averaged metrics.
        """
        ...


class PredictFn(Protocol):
    def __call__(self, params: Params, batch: Batch) -> PyTree:
        """
        Runs prediction on a batch.

        Args:
            params (Params): Current model parameters.
            batch (Batch): The input batch.

        Returns:
            PyTree: The predictions, batched along the leading dim.
        """
        ...


def process_aux(out: Union[Array, Tuple[Array, PyTree]], has_aux: bool = True) -> Metrics:
    """
    Processes the output of a step function to extract metrics.

    Args:
        out: The output from the step function. Can be just loss or (loss, aux).
        has_aux: Whether the output contains auxiliary data (metrics).

    Returns:
        A dictionary of metrics. If no aux data, returns {'loss': out}.
    """
    if has_aux:
        _, metrics = out
    else:
        metrics = {"loss": out}
    return metrics  # type: ignore


def split_microbatches(batch: Batch, n: int) -> Batch:
    """Splits the leading dim of every leaf into micro-batches.

    Args:
        batch: The input batch. Every leaf's leading dim must be divisible by `n`.
        n: Number of micro-batches.

    Returns:
        The batch with leaves reshaped from (n * m, ...) to (n, m, ...).
    """
    return jax.tree.map(lambda x: rearrange(x, "(m g) ... -> g m ...", g=n), batch)


def merge_microbatches(batch: Batch) -> Batch:
    """Merges micro-batches back into a flat batch. Inverse of `split_microbatches`.

    Args:
        batch: The micro-batched input, with leaves of shape (n, m, ...).

    Returns:
        The batch with leaves reshaped to (n * m, ...).
    """
    return jax.tree.map(lambda x: rearrange(x, "g m ... -> (m g) ..."), batch)
