import asyncio
import json
import os
import pickle
import shutil
import tempfile
import threading
import time
from typing import Any

import jax
import tensorflow as tf
from etils import epath

from stax.logger import staxLogger as logger
from stax.multihost_utils import process_allgather_over_mesh, sync_over_mesh
from stax.utils import get_rank

GB = 1024**3
COMMIT_FILE = "COMMITTED"
CONCURRENT_CHUNK_LIMIT = 8


def parent_dir(filename):
    """Return everything before the last '/' in filename."""
    return filename.rsplit("/", 1)[0]


def name(filename):
    """Return everything after the last '/' in filename."""
    return filename.rsplit("/", 1)[1]


def _write_text(path, text):
    if "gs://" in path:
        with tf.io.gfile.GFile(path, "w") as f:
            f.write(text)
    else:
        with open(path, "w") as f:
            f.write(text)


def _read_text(path):
    if "gs://" in path:
        with tf.io.gfile.GFile(path, "r") as f:
            return f.read()
    with open(path) as f:
        return f.read()


"""
based on https://github.com/danijar/elements/blob/main/elements/checkpoint.py
"""


class Checkpoint:
    def __init__(self, filename):
        self._filename = filename
        self._values = {}

    def __setattr__(self, name, value):
        if name in ("exists", "save", "load"):
            return super().__setattr__(name, value)
        if name.startswith("_"):
            return super().__setattr__(name, value)
        self._values[name] = value

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._values[name]
        except KeyError:
            raise ValueError(name)

    def save(self, filename=None, keys=None):
        """Write the stored values to a chunked checkpoint directory.

        Args:
            filename: Directory to write to. Defaults to the one given at construction.
            keys: Names of the values to save. Defaults to all of them.
        """
        assert self._filename or filename
        filename = filename or self._filename
        logger.info(f"[checkpointer] Writing chunked checkpoint to directory: {filename}")
        self._save(filename, keys)

    def _save(self, filename, keys):
        start_time = time.time()
        keys = tuple(self._values.keys() if keys is None else keys)
        assert all([not k.startswith("_") for k in keys]), keys
        data = {k: self._values[k] for k in keys}
        data["_timestamp"] = time.time()

        flat_data, treedef = jax.tree_util.tree_flatten(data)

        check_dir = "/tmp" if "gs://" in filename else filename
        if "gs://" not in filename:
            os.makedirs(filename, exist_ok=True)

        free_space = shutil.disk_usage(check_dir).free
        max_concurrent_chunks = max(1, min(CONCURRENT_CHUNK_LIMIT, int(free_space * 0.25 / GB)))
        logger.info(
            f"[checkpointer] Allowed storage: {free_space * 0.25 / GB:.2f}GB. Limiting concurrency to {max_concurrent_chunks} chunks."
        )

        if "gs://" in filename:
            tf.io.gfile.makedirs(filename)

        async def _upload_all_chunks():
            sem = asyncio.Semaphore(max_concurrent_chunks)

            async def sem_worker(func, *args):
                async with sem:
                    return await asyncio.to_thread(func, *args)

            current_chunk = []
            current_size = 0
            MAX_CHUNK_BYTES = GB

            chunks_to_upload = []

            for item in flat_data:
                item_size = getattr(item, "nbytes", 8)

                if current_size + item_size > MAX_CHUNK_BYTES and current_chunk:
                    chunks_to_upload.append(current_chunk)
                    current_chunk = []
                    current_size = 0

                current_chunk.append(item)
                current_size += item_size

            if current_chunk:
                chunks_to_upload.append(current_chunk)

            total_chunks = len(chunks_to_upload)
            tasks = []

            for idx, chunk_data in enumerate(chunks_to_upload):
                tasks.append(sem_worker(self._write_and_upload_chunk, filename, idx, chunk_data, total_chunks))

            def _write_treedef():
                treedef_path = f"{filename}/treedef.pkl"
                if "gs://" in filename:
                    with tf.io.gfile.GFile(treedef_path, "wb") as f:
                        pickle.dump(treedef, f)
                else:
                    with open(treedef_path, "wb") as f:
                        pickle.dump(treedef, f)

            tasks.append(asyncio.to_thread(_write_treedef))

            await asyncio.gather(*tasks)
            return total_chunks

        total_chunks = asyncio.run(_upload_all_chunks())
        _write_text(f"{filename}/{COMMIT_FILE}", json.dumps({"chunks": total_chunks, "timestamp": time.time()}))

        elapsed = time.time() - start_time
        logger.info(f"[checkpointer] Successfully wrote chunked checkpoint asynchronously in {elapsed:.3f}s.")

    def _write_and_upload_chunk(self, base_dir, chunk_idx, chunk_data, total_chunks):
        logger.info(f"[checkpointer] Writing chunk {chunk_idx + 1}/{total_chunks}...")
        fd, tmp_local = tempfile.mkstemp(prefix=f"chunk_{chunk_idx}_", suffix=".pkl", dir="/tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(chunk_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            dest_path = f"{base_dir}/chunk_{chunk_idx}.pkl"
            if "gs://" in base_dir:
                tf.io.gfile.copy(tmp_local, dest_path, overwrite=True)
            else:
                shutil.move(tmp_local, dest_path)
        finally:
            os.remove(tmp_local)

    def load_as_dict(self, filename=None):
        """Read a chunked checkpoint directory.

        Args:
            filename: Directory to read from. Defaults to the one given at construction.

        Returns:
            A dictionary of the saved values, plus the save time under '_timestamp'.
        """
        assert self._filename or filename
        filename = filename or self._filename
        logger.info(f"[checkpointer] Reading chunked checkpoint from directory: {filename}")
        return asyncio.run(self._load_as_dict_async(filename))

    async def _load_as_dict_async(self, filename):
        is_gcs = "gs://" in filename

        def _read_bytes(path):
            if is_gcs:
                with tf.io.gfile.GFile(path, "rb") as f:
                    return f.read()
            else:
                with open(path, "rb") as f:
                    return f.read()

        # first load the tree metadata blocking
        treedef_path = f"{filename}/treedef.pkl"
        treedef = pickle.loads(await asyncio.to_thread(_read_bytes, treedef_path))

        commit = json.loads(await asyncio.to_thread(_read_text, f"{filename}/{COMMIT_FILE}"))
        chunk_indices = list(range(commit["chunks"]))

        sem = asyncio.Semaphore(CONCURRENT_CHUNK_LIMIT)

        async def _load_chunk(chunk_idx):
            chunk_path = f"{filename}/chunk_{chunk_idx}.pkl"
            async with sem:
                logger.info(f"[checkpointer] Loading chunk {chunk_idx + 1}/{len(chunk_indices)}...")
                raw = await asyncio.to_thread(_read_bytes, chunk_path)
                return pickle.loads(raw)

        start = time.time()
        chunks = await asyncio.gather(*[_load_chunk(idx) for idx in chunk_indices])
        end = time.time()

        flat_data = []
        for chunk in chunks:
            flat_data.extend(chunk)

        data = jax.tree_util.tree_unflatten(treedef, flat_data)

        step = name(filename)
        logger.info(f"[checkpointer] Loaded chunked checkpoint from {step} in {end - start:.3f}s.")
        return data


class OldCheckpointer:
    def __init__(
        self,
        output_dir: str,
        max_to_keep: int = 1,
        *,
        train_mesh: jax.sharding.Mesh | None = None,
        keep_every: int | None = None,
    ):
        """Initialize the checkpointer.

        Args:
            output_dir: Google Cloud Storage path (must start with 'gs').
            max_to_keep: Number of most recent checkpoints to retain. If 0 or less, all are kept.
            train_mesh: Mesh with axes ('processes', 'local_devices') used to gather and synchronize
                across processes. If None, all processes are used.
            keep_every: Additionally preserve every checkpoint whose step is a multiple of this value.

        Raises:
            AssertionError: If output_dir does not start with 'gs'.
        """
        if not output_dir.startswith("gs"):
            raise AssertionError("output_dir must be a valid GCS path starting with gs")

        self.output_dir = output_dir
        if not self.output_dir.endswith("/"):
            self.output_dir = self.output_dir + "/"
        self.max_to_keep = max_to_keep
        self.keep_every = keep_every
        self.train_mesh = train_mesh
        self.directory = epath.Path(self.output_dir)
        self.rank = get_rank()
        self.checkpoint_thread: threading.Thread | None = None

        if self.rank == 0 and not self.directory.exists():
            logger.info(f"[checkpointer] Creating checkpoint directory at {self.directory}")
            self.directory.mkdir(parents=True, exist_ok=True)

    def block_until_ready(self):
        """Block until the pending checkpoint write, if any, has completed."""
        if self.checkpoint_thread is not None:
            self.checkpoint_thread.join()
            self.checkpoint_thread = None

    def save(self, step: int, checkpoint_data: dict, metadata: dict | None = None):
        """Save a checkpoint from rank 0 in a background thread.

        Waits for any previous write first. A step that is already committed is not overwritten.

        Args:
            step: Training step number.
            checkpoint_data: Model state or other data to checkpoint. Arrays are gathered to host memory.
            metadata: Metadata to save alongside the data. Defaults to an empty dict.
        """
        def _maybe_gather(x):
            if isinstance(x, jax.Array):
                if x.is_fully_addressable:
                    return jax.device_get(x)
                return process_allgather_over_mesh(x, tiled=True, mesh=self.train_mesh)
            return x

        checkpoint_data = jax.tree.map(_maybe_gather, checkpoint_data)
        data = {
            "checkpoint_data": checkpoint_data,
            "metadata": metadata or {},
        }

        self.block_until_ready()

        if self.rank == 0:
            filename = f"{self.output_dir}{step}"

            def _write():
                target = epath.Path(filename)
                if self.is_committed(target):
                    logger.warning(f"[checkpointer] Step {step} is already committed at {target}, not overwriting it.")
                    return
                if target.exists():
                    logger.info(f"[checkpointer] Removing incomplete directory before saving: {target}")
                    target.rmtree()
                checkpoint = Checkpoint(filename)
                checkpoint.data = data
                checkpoint.save()
                del checkpoint
                self._maybe_delete_old_checkpoints()

            self.checkpoint_thread = threading.Thread(target=_write, daemon=True)
            self.checkpoint_thread.start()

        sync_over_mesh("checkpoint_save_sync", self.train_mesh)

    def restore(self, *, step: int | None = None):
        """Restore a checkpoint.

        Args:
            step: Step to restore. Defaults to the latest committed step.

        Returns:
            A tuple of (checkpoint_data, metadata), or None if step is None and no checkpoint exists.
        """
        if step is None:
            step = self.latest_step
            if step is None:
                logger.info("[checkpointer] No checkpoint found to restore.")
                return None

        path_name = f"{self.output_dir}{step}"
        checkpoint = Checkpoint(path_name)
        data: dict[str, Any] = checkpoint.load_as_dict()["data"]
        del checkpoint
        return data["checkpoint_data"], data["metadata"]

    def _maybe_delete_old_checkpoints(self):
        if self.rank != 0:
            return
        dirs = self.get_dirs()
        if dirs is None:
            return
        committed = [d for d in dirs if self.is_committed(d)]
        if committed:
            newest = int(committed[-1].name)
            for d in dirs:
                if int(d.name) < newest and not self.is_committed(d):
                    logger.info(f"[checkpointer] Deleting incomplete checkpoint directory: {d}")
                    d.rmtree()
        if self.max_to_keep > 0 and len(committed) > self.max_to_keep:
            for d in committed[: -self.max_to_keep]:
                if self.keep_every and int(d.name) % self.keep_every == 0:
                    logger.info(f"[checkpointer] Keeping old checkpoint directory by keep_every policy: {d}")
                    continue
                logger.info(f"[checkpointer] Deleting old checkpoint directory: {d}")
                d.rmtree()

    @staticmethod
    def is_committed(d: epath.Path) -> bool:
        """Check whether a checkpoint was written completely.

        Args:
            d: The checkpoint directory.

        Returns:
            True if the directory contains the commit file.
        """
        return (d / COMMIT_FILE).exists()

    def get_dirs(self) -> list[epath.Path] | None:
        """Return all checkpoint directories sorted by step, or None if output_dir doesn't exist."""
        if not self.directory.exists():
            return None
        dirs = [f for f in self.directory.iterdir() if f.is_dir() and f.name.isdigit()]
        dirs = sorted(dirs, key=lambda x: int(x.name))
        return dirs

    def committed_dirs(self) -> list[epath.Path]:
        """Return the completely written checkpoint directories sorted by step."""
        return [d for d in self.get_dirs() or [] if self.is_committed(d)]

    @property
    def latest_step(self) -> int | None:
        """Step of the latest committed checkpoint, or None if there is none."""
        ds = self.committed_dirs()
        if not ds:
            return None
        return int(ds[-1].name)
