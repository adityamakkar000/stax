import abc
from functools import partial

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, PyTree
from optax import GradientTransformation

from stax.sharding import Shardings


class modelBase(abc.ABC):
    """
    Main model abstract base class.
    This class provides foundational methods for model initialization and checkpoint loading.
    """

    @abc.abstractmethod
    def _init_model(self, rng: Array, tx: GradientTransformation | None) -> PyTree:
        """Initialize the model state. Must be implemented by subclasses.

        Args:
            rng (Array): PRNG key for parameter initialization.
            tx (GradientTransformation | None): Optimizer used to create the optimizer state, if any.

        Returns:
            PyTree: A dictionary with keys 'params' and 'opt_state' ('opt_state' is None without `tx`).
        """
        raise NotImplementedError("This function hasn't been implemented yet")

    def init_state(self, rng: Array, sharding: Shardings, tx: GradientTransformation | None = None) -> PyTree:
        """Initialize the model state directly into its target shardings.

        Args:
            rng (Array): PRNG key for parameter initialization.
            sharding (Shardings): Shardings for the params and optimizer state.
            tx (GradientTransformation | None): Optimizer used to create the optimizer state, if any.

        Returns:
            PyTree: The sharded state returned by `_init_model`.
        """
        out_shardings = {"params": sharding.param_sharding, "opt_state": sharding.opt_state_sharding if tx else None}

        def init_fn(rng: Array) -> PyTree:
            state = self._init_model(rng, tx=tx)
            if tx is not None:
                # NOTE: we must keep the opt state on the device once so that we avoid host comms which crash single-slice runs
                device_sharding = jax.tree.map(lambda s: s.with_memory_kind("device"), sharding.opt_state_sharding)
                state["opt_state"] = jax.lax.with_sharding_constraint(state["opt_state"], device_sharding)
            return state

        return jax.jit(
            init_fn,
            in_shardings=NamedSharding(sharding.mesh, P()),
            out_shardings=out_shardings,
        )(rng)

    def init_abstract_state(self, rng: Array, tx: GradientTransformation | None = None) -> PyTree:
        """Compute the shapes and dtypes of the model state without allocating it.

        Args:
            rng (Array): PRNG key for parameter initialization.
            tx (GradientTransformation | None): Optimizer used to create the optimizer state, if any.

        Returns:
            PyTree: The state returned by `_init_model`, with `jax.ShapeDtypeStruct` leaves.
        """
        return jax.eval_shape(partial(self._init_model, tx=tx), rng)

    def count_params(self, params: PyTree) -> int:
        """
        Calculate the total number of parameters in the model.

        Args:
            params (PyTree): The model parameters.

        Returns:
            int: Total number of parameters.
        """

        return jax.tree.reduce(lambda acc, p: acc + p.size, params, 0)


class HFModelBase(modelBase):
    """
    Hugging Face model abstract base class.
    This class provides methods for loading models from Hugging Face.
    """

    @abc.abstractmethod
    def load_from_hf(self, params: PyTree, model_name: str) -> PyTree:
        """
        Load model weights from Hugging Face.

        Args:
            params (PyTree): The model parameters to load the weights into.
            model_name (str): The name or path of the Hugging Face model.

        Returns:
            PyTree: The loaded model weights.
        """
        raise NotImplementedError("This function hasn't been implemented yet")
