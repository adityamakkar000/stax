import jax
from absl import logging


class Logger:
    def info(self, *args, log_for_all=False):
        """Log a message at INFO level.

        Args:
            *args: Message and format arguments passed to `absl.logging.info`.
            log_for_all: If True, log from every process instead of only process 0.
        """
        if log_for_all or self.should_log:
            logging.info(*args, stacklevel=2)

    def warning(self, *args, log_for_all=False):
        """Log a message at WARNING level.

        Args:
            *args: Message and format arguments passed to `absl.logging.warning`.
            log_for_all: If True, log from every process instead of only process 0.
        """
        if log_for_all or self.should_log:
            logging.warning(*args, stacklevel=2)

    @property
    def should_log(self):
        """Whether the current process is process 0."""
        return jax.process_index() == 0


staxLogger = Logger()

__all__ = ["staxLogger"]
