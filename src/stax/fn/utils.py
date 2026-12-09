from typing import Any, Callable, Dict, Protocol, Tuple, Union

import jax
from einops import rearrange
from jaxtyping import Array, PyTree

from stax.model_module import modelBase

Params = PyTree
Batch = PyTree
OptState = PyTree
Metrics = Dict[str, Array]

# StepFn: (model, params, batch, train=True/False) -> Union[loss, (loss, aux)]
StepFn = Callable[[modelBase, PyTree, PyTree, bool], Union[Array, Tuple[Array, PyTree]]]
# SingleStepFn: (params, batch, train=True/False) -> Union[loss, (loss, aux)]
SingleStepFn = Callable[[PyTree, PyTree, bool], Union[Array, Tuple[Array, PyTree]]]


class TrainFn(Protocol):
    def __call__(self, params: Params, opt_state: OptState, batch: Batch) -> Dict[str, Any]:
        """
        Performs a training step, including gradient calculation and parameter updates.

        Args:
            params (Params): Current model parameters.
            opt_state (OptState): Current optimizer state.
            batch (Batch): The input batch.

        Returns:
            Dict[str, Any]: A dictionary containing updated 'metrics', 'params', and 'opt_state'.
        """
        ...


class ValFn(Protocol):
    def __call__(self, params: Params, batch: Batch) -> Metrics:
        """
        Performs a validation step over batches.

        Args:
            params (Params): Current model parameters.
            batch (Batch): The input batch.
        Returns:
            Metrics: A dictionary of averaged metrics.
        """
        ...


class PredictFn(Protocol):
    def __call__(self, params: Params, batch: Batch) -> PyTree: ...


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
    return jax.tree.map(lambda x: rearrange(x, "(m g) ... -> g m ...", g=n), batch)


def merge_microbatches(batch: Batch) -> Batch:
    return jax.tree.map(lambda x: rearrange(x, "g m ... -> (m g) ..."), batch)
