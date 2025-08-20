import random
from collections import deque
from typing import Any, Dict, Optional, Union

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int = 1_000_000, device: str = "cuda"):
        """
        A fully generic replay buffer that handles arbitrary transition dictionaries.

        Args:
            capacity: Maximum number of transitions to store
            device: Device where tensors will be stored (cpu/cuda)
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        self.device = device
        self._keys = None  # Will be set after first addition
        self._size = 0

    def add(
        self, transition: Dict[str, Union[torch.Tensor, np.ndarray, float, int, bool]]
    ):
        """
        Add a single transition to the buffer.

        Args:
            transition: Dictionary with any structure containing transition data
        """
        # Convert all values to numpy arrays
        processed = {}
        for k, v in transition.items():
            if torch.is_tensor(v):
                processed[k] = v.cpu().numpy()
            elif isinstance(v, (float, int, bool)):
                processed[k] = np.array(v)
            else:
                processed[k] = v  # Assume already numpy array

        # Set keys if first addition
        if self._keys is None:
            self._keys = set(processed.keys())

        self.buffer.append(processed)
        self._size = min(self._size + 1, self.capacity)

    def add_batch(self, batch: Dict[str, torch.Tensor]):
        """
        Add a batch of transitions to the buffer efficiently.

        Args:
            batch: Dictionary of batched tensors where each value has shape [batch_size, ...]
        """
        # Convert batch to numpy and validate keys
        numpy_batch = {}
        for k, v in batch.items():
            numpy_batch[k] = v.cpu().numpy()

        # Set keys if first addition
        if self._keys is None:
            self._keys = set(numpy_batch.keys())

        batch_size = next(iter(numpy_batch.values())).shape[0]

        # Handle overflow
        if self._size + batch_size > self.capacity:
            num_to_remove = self._size + batch_size - self.capacity
            for _ in range(num_to_remove):
                if self.buffer:
                    self.buffer.popleft()
                    self._size -= 1

        # Add transitions
        for i in range(batch_size):
            transition = {k: v[i] for k, v in numpy_batch.items()}
            self.buffer.append(transition)
            self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Optional[Dict[str, torch.Tensor]]:
        """
        Sample a batch of transitions, returning None only if buffer is empty.

        Args:
            batch_size: Desired batch size (will return smaller if buffer is smaller)

        Returns:
            Dictionary of batched tensors, or None if buffer is empty
        """
        if len(self.buffer) == 0:
            return None

        # Sample min(batch_size, len(buffer)) transitions
        sample_size = min(batch_size, len(self.buffer))
        sampled_transitions = random.sample(self.buffer, sample_size)

        # Convert to torch tensors
        batch = {}
        for key in self._keys:
            try:
                # Stack along first dimension
                batch[key] = (
                    torch.from_numpy(np.stack([t[key] for t in sampled_transitions]))
                    .float()
                    .to(self.device)
                )
            except KeyError:
                raise KeyError(f"Key {key} missing from some transitions in buffer")

        return batch

    def sample_exact(self, batch_size: int) -> Optional[Dict[str, torch.Tensor]]:
        """
        Sample exactly batch_size transitions or return None if not enough available.
        """
        if len(self.buffer) < batch_size:
            return None
        return self.sample(batch_size)

    def __len__(self):
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        return len(self.buffer) >= batch_size

    def clear(self):
        self.buffer.clear()
        self._size = 0
        self._keys = None

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about buffer contents"""
        if len(self.buffer) == 0:
            return {}

        stats = {
            "size": len(self.buffer),
            "capacity": self.capacity,
            "keys": list(self._keys),
            "sample_shapes": {
                k: self.buffer[0][k].shape
                for k in self._keys
                if hasattr(self.buffer[0][k], "shape")
            },
        }
        return stats
