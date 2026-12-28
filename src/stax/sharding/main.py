import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, PyTree

from stax.logger import staxLogger as logger
from stax.sharding.config import AXIS_NAMES, DataSharding, DataShardings, MeshConfig, ShardingConfig, Shardings


def resolve_axis_sizes(axis_sizes: tuple[int, ...], n_devices: int) -> tuple[int, ...]:
    """Fill in the axis size given as -1, if any, so that the axes cover all devices.

    Args:
        axis_sizes: Size of each mesh axis. At most one may be -1, meaning it is inferred.
        n_devices: Total number of devices.

    Returns:
        The resolved axis sizes, whose product is `n_devices`.

    Raises:
        ValueError: If more than one size is negative or the sizes don't fit `n_devices`.
    """
    axis_sizes_list = list(axis_sizes)
    less_than_zero = [i for i, s in enumerate(axis_sizes) if s < 0]
    if len(less_than_zero) > 1:
        raise ValueError(f"axis_sizes contains {len(less_than_zero)} negative values, which is not allowed")
    if len(less_than_zero) == 1:
        if (n_devices % (-1 * (product := np.prod(axis_sizes)))) != 0:
            raise ValueError(f"Cannot resolve axis_sizes with one negative value: {axis_sizes} for {n_devices} devices")
        axis_sizes_list[less_than_zero[0]] = int(n_devices // (-1 * product))
    if np.prod(axis_sizes_list) != n_devices:
        raise ValueError(f"Resolved axis_sizes {axis_sizes_list} do not match number of devices {n_devices}")
    return tuple(axis_sizes_list)


def setup_mesh(mesh_config: MeshConfig, devices: np.ndarray | None = None) -> Mesh:
    """Create the device mesh and set it as the global JAX mesh.

    Args:
        mesh_config: Size of each mesh axis.
        devices: Devices to build the mesh from. If None, all devices are used.

    Returns:
        The created mesh.

    Raises:
        ValueError: If JAX distributed is not initialized or the axis sizes don't fit the devices.
    """
    if not jax.distributed.is_initialized():
        raise ValueError("jax distributed has not been initialized")

    if devices is None:
        devices = np.array(jax.devices())
    n_devices = np.prod(devices.shape)

    axis_sizes = mesh_config.axes

    axis_type = (jax.sharding.AxisType.Auto,) * len(axis_sizes)
    axis_sizes = resolve_axis_sizes(axis_sizes, n_devices)
    axis_names = AXIS_NAMES.full_mesh()

    try:
        mesh = jax.make_mesh(axis_sizes, axis_names, axis_type, devices=list(devices))
    except Exception as _:
        # if jax cannot create optimal mesh layout, make a manual mesh
        logger.warning("Failed to create mesh with make_mesh, falling back to `jax.sharding.Mesh`")
        mesh = Mesh(devices, axis_names, axis_type)

    jax.set_mesh(mesh)
    logger.info(f"setup mesh : {mesh}")
    logger.info("Set `xla_tpu_enable_latency_hiding_scheduler=false` for better comms-compute overlap")
    return mesh


def get_sharding(mesh: Mesh, config: ShardingConfig) -> Shardings:
    """Create the shardings for the params, optimizer state and metrics.

    Adapted from https://github.com/kvfrans/jaxtransformer

    Args:
        mesh: The device mesh from `setup_mesh`.
        config: Shapes of the params and optimizer state, and the options for sharding them.
            Leaves smaller than `config.min_bytes_for_fsdp` are replicated.

    Returns:
        The shardings, along with the mesh. Metrics are always replicated.

    Raises:
        ValueError: If a leaf's shape is incompatible with the sharding chosen for it.
    """
    assert tuple(mesh.axis_names) == AXIS_NAMES.full_mesh(), f"mesh axes {mesh.axis_names} != {AXIS_NAMES.full_mesh()}"

    replicate_sharding = NamedSharding(mesh, P())

    def shard_param(path, param: Array):
        if (param.size * param.dtype.itemsize) < config.min_bytes_for_fsdp:
            return replicate_sharding
        path_str = jax.tree_util.keystr(path)
        pspec = config.weight_shard_fn(path_str, param).pspec
        if len(pspec) > param.ndim:
            raise ValueError(f"{path_str}: sharding {pspec} has more dims than param shape {param.shape}")
        for dim, axis in enumerate(pspec):
            if axis is not None and param.shape[dim] % mesh.shape[axis] != 0:
                raise ValueError(
                    f"{path_str}: dim {dim} (size {param.shape[dim]}) not divisible by mesh axis '{axis}' "
                    f"(size {mesh.shape[axis]})"
                )
        return NamedSharding(mesh, pspec)

    param_sharding = jax.tree.map_with_path(shard_param, config.params_shape)
    opt_state_sharding = jax.tree.map_with_path(shard_param, config.opt_state_shape)
    metrics_sharding = replicate_sharding

    if config.opt_state_offload:
        opt_state_sharding = jax.tree.map(lambda x: x.with_memory_kind("pinned_host"), opt_state_sharding)

    return Shardings(param_sharding, opt_state_sharding, metrics_sharding, mesh, config.opt_state_offload)


def get_data_sharding(mesh: Mesh, data_sharding: PyTree[DataSharding]) -> DataShardings:
    """Create the shardings for a batch and a function to shard it.

    Args:
        mesh: The device mesh from `setup_mesh`.
        data_sharding: Pytree of DataSharding specs matching the structure of the batch.

    Returns:
        DataShardings holding the shardings and `shard_data`, which assembles each host's local
        batch into global sharded arrays.
    """
    num_hosts = mesh.devices.size // jax.local_device_count()
    sharding = jax.tree.map(lambda spec: NamedSharding(mesh, spec.pspec), data_sharding)

    def put(spec: DataSharding, target: NamedSharding, x: Array | None) -> Array | None:
        if x is None:
            return None
        if spec.dp is None:
            return jax.make_array_from_process_local_data(target, x, x.shape)
        if spec.dp >= x.ndim:
            raise ValueError(f"{spec} out of bounds for batch shape {x.shape}")

        local_sharding = NamedSharding(mesh, P(*[None] * spec.dp, AXIS_NAMES.full_mesh()))
        global_shape = (*x.shape[: spec.dp], x.shape[spec.dp] * num_hosts, *x.shape[spec.dp + 1 :])
        global_x = jax.make_array_from_process_local_data(local_sharding, x, global_shape)
        return jax.device_put(global_x, target)

    def shard_data(batch: PyTree) -> PyTree:
        return jax.tree.map(put, data_sharding, sharding, batch)

    return DataShardings(sharding, shard_data)
