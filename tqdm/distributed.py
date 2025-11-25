"""
Distributed progress bar for tqdm.
Supports unstable networks and large-scale distributed tasks with fault tolerance.
"""
import time
import json
import msgpack
import zlib
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from threading import Thread, Lock
from concurrent.futures import ThreadPoolExecutor

import redis
from redis.exceptions import RedisError

from .std import tqdm as tqdm_std
from .std import TqdmWarning, TqdmError


class ShardStatus(Enum):
    """Status of a task shard."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SUSPENDED = "suspended"


@dataclass
class ShardMetadata:
    """Metadata for a task shard."""
    shard_id: str
    total_tasks: int
    description: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


@dataclass
class ShardState:
    """Current state of a task shard."""
    status: ShardStatus = ShardStatus.PENDING
    completed_tasks: int = 0
    worker_id: Optional[str] = None
    lease_expiry: float = 0.0
    error_message: Optional[str] = None
    last_updated: float = field(default_factory=time.time)


class DistributedStore(ABC):
    """Abstract base class for distributed state storage."""

    @abstractmethod
    def get_shard_metadata(self, shard_id: str) -> Optional[ShardMetadata]:
        """Get metadata for a specific shard."""
        pass

    @abstractmethod
    def set_shard_metadata(self, shard_id: str, metadata: ShardMetadata) -> bool:
        """Set metadata for a specific shard."""
        pass

    @abstractmethod
    def get_shard_state(self, shard_id: str) -> Optional[ShardState]:
        """Get current state for a specific shard."""
        pass

    @abstractmethod
    def set_shard_state(self, shard_id: str, state: ShardState) -> bool:
        """Set current state for a specific shard."""
        pass

    @abstractmethod
    def get_all_shard_ids(self) -> List[str]:
        """Get all shard IDs in the store."""
        pass

    @abstractmethod
    def acquire_lease(self, shard_id: str, worker_id: str, lease_duration: float) -> bool:
        """Acquire a lease for a shard."""
        pass

    @abstractmethod
    def renew_lease(self, shard_id: str, worker_id: str, lease_duration: float) -> bool:
        """Renew a lease for a shard."""
        pass

    @abstractmethod
    def release_lease(self, shard_id: str, worker_id: str) -> bool:
        """Release a lease for a shard."""
        pass

    @abstractmethod
    def get_lease_expiry(self, shard_id: str) -> float:
        """Get the lease expiry time for a shard."""
        pass


class RedisStore(DistributedStore):
    """Redis implementation of distributed state storage."""

    def __init__(self, redis_client: redis.Redis, prefix: str = "tqdm_dist:"):
        self.redis = redis_client
        self.prefix = prefix
        self._lock = Lock()

    def _metadata_key(self, shard_id: str) -> str:
        return f"{self.prefix}metadata:{shard_id}"

    def _state_key(self, shard_id: str) -> str:
        return f"{self.prefix}state:{shard_id}"

    def _lease_key(self, shard_id: str) -> str:
        return f"{self.prefix}lease:{shard_id}"

    def _serialize(self, data: Any) -> bytes:
        """Serialize data using msgpack and compress with zlib."""
        return zlib.compress(msgpack.packb(data))

    def _deserialize(self, data: bytes) -> Any:
        """Deserialize data by decompressing with zlib and unpacking with msgpack."""
        return msgpack.unpackb(zlib.decompress(data))

    def get_shard_metadata(self, shard_id: str) -> Optional[ShardMetadata]:
        try:
            data = self.redis.get(self._metadata_key(shard_id))
            if data is None:
                return None
            data_dict = self._deserialize(data)
            return ShardMetadata(**data_dict)
        except RedisError as e:
            raise TqdmError(f"Failed to get shard metadata: {e}")

    def set_shard_metadata(self, shard_id: str, metadata: ShardMetadata) -> bool:
        try:
            data = self._serialize(metadata.__dict__)
            return self.redis.set(self._metadata_key(shard_id), data)
        except RedisError as e:
            raise TqdmError(f"Failed to set shard metadata: {e}")

    def get_shard_state(self, shard_id: str) -> Optional[ShardState]:
        try:
            data = self.redis.get(self._state_key(shard_id))
            if data is None:
                return None
            data_dict = self._deserialize(data)
            data_dict['status'] = ShardStatus(data_dict['status'])
            return ShardState(**data_dict)
        except RedisError as e:
            raise TqdmError(f"Failed to get shard state: {e}")

    def set_shard_state(self, shard_id: str, state: ShardState) -> bool:
        try:
            data_dict = state.__dict__.copy()
            data_dict['status'] = state.status.value
            data = self._serialize(data_dict)
            return self.redis.set(self._state_key(shard_id), data)
        except RedisError as e:
            raise TqdmError(f"Failed to set shard state: {e}")

    def get_all_shard_ids(self) -> List[str]:
        try:
            metadata_keys = self.redis.keys(f"{self.prefix}metadata:*")
            return [key.decode().split(":")[-1] for key in metadata_keys]
        except RedisError as e:
            raise TqdmError(f"Failed to get all shard IDs: {e}")

    def acquire_lease(self, shard_id: str, worker_id: str, lease_duration: float) -> bool:
        try:
            key = self._lease_key(shard_id)
            expiry = time.time() + lease_duration
            # Use SETNX to acquire lease atomically
            if self.redis.setnx(key, f"{worker_id}:{expiry}"):
                # Set expiration time for the key
                self.redis.expireat(key, int(expiry))
                return True
            # Check if lease has expired
            current_value = self.redis.get(key)
            if current_value is None:
                return False
            current_worker, current_expiry = current_value.decode().split(":", 1)
            current_expiry = float(current_expiry)
            if current_expiry < time.time():
                # Lease has expired, try to acquire it
                new_value = f"{worker_id}:{expiry}"
                # Use GETSET to atomically get the old value and set the new one
                old_value = self.redis.getset(key, new_value)
                if old_value == current_value:
                    # We successfully acquired the expired lease
                    self.redis.expireat(key, int(expiry))
                    return True
            return False
        except RedisError as e:
            raise TqdmError(f"Failed to acquire lease: {e}")

    def renew_lease(self, shard_id: str, worker_id: str, lease_duration: float) -> bool:
        try:
            key = self._lease_key(shard_id)
            current_value = self.redis.get(key)
            if current_value is None:
                return False
            current_worker, current_expiry = current_value.decode().split(":", 1)
            if current_worker != worker_id:
                # Lease is held by another worker
                return False
            # Renew the lease
            new_expiry = time.time() + lease_duration
            new_value = f"{worker_id}:{new_expiry}"
            self.redis.set(key, new_value)
            self.redis.expireat(key, int(new_expiry))
            return True
        except RedisError as e:
            raise TqdmError(f"Failed to renew lease: {e}")

    def release_lease(self, shard_id: str, worker_id: str) -> bool:
        try:
            key = self._lease_key(shard_id)
            current_value = self.redis.get(key)
            if current_value is None:
                return True
            current_worker, _ = current_value.decode().split(":", 1)
            if current_worker != worker_id:
                # Lease is held by another worker
                return False
            # Delete the lease key
            self.redis.delete(key)
            return True
        except RedisError as e:
            raise TqdmError(f"Failed to release lease: {e}")

    def get_lease_expiry(self, shard_id: str) -> float:
        try:
            key = self._lease_key(shard_id)
            current_value = self.redis.get(key)
            if current_value is None:
                return 0.0
            _, current_expiry = current_value.decode().split(":", 1)
            return float(current_expiry)
        except RedisError as e:
            raise TqdmError(f"Failed to get lease expiry: {e}")


class DistributedTqdmMaster:
    """Master node for distributed tqdm progress bar."""

    def __init__(self,
                 store: DistributedStore,
                 total_shards: int,
                 shard_size: int,
                 description: str = "",
                 refresh_interval: float = 1.0,
                 lease_timeout: float = 30.0,
                 heal_timeout: float = 60.0,
                 **tqdm_kwargs):
        self.store = store
        self.total_shards = total_shards
        self.shard_size = shard_size
        self.description = description
        self.refresh_interval = refresh_interval
        self.lease_timeout = lease_timeout
        self.heal_timeout = heal_timeout
        self.tqdm_kwargs = tqdm_kwargs

        self.total_tasks = total_shards * shard_size
        self._running = False
        self._thread: Optional[Thread] = None
        self._lock = Lock()
        self._tqdm: Optional[tqdm_std] = None

        # Initialize shards in the store
        self._initialize_shards()

    def _initialize_shards(self):
        """Initialize all shards in the distributed store."""
        for i in range(self.total_shards):
            shard_id = f"shard_{i}"
            metadata = ShardMetadata(
                shard_id=shard_id,
                total_tasks=self.shard_size,
                description=f"{self.description} - Shard {i}"
            )
            self.store.set_shard_metadata(shard_id, metadata)
            state = ShardState(status=ShardStatus.PENDING)
            self.store.set_shard_state(shard_id, state)

    def _update_progress(self):
        """Update progress bar based on current shard states."""
        while self._running:
            try:
                # Get all shard states
                shard_ids = self.store.get_all_shard_ids()
                completed_tasks = 0
                active_shards = 0
                suspect_shards = 0

                for shard_id in shard_ids:
                    state = self.store.get_shard_state(shard_id)
                    if state is None:
                        continue

                    if state.status == ShardStatus.COMPLETED:
                        completed_tasks += state.completed_tasks
                    elif state.status == ShardStatus.IN_PROGRESS:
                        completed_tasks += state.completed_tasks
                        active_shards += 1
                        # Check if lease has expired
                        lease_expiry = self.store.get_lease_expiry(shard_id)
                        if lease_expiry < time.time():
                            suspect_shards += 1
                            # Mark shard as suspended if lease expired
                            state.status = ShardStatus.SUSPENDED
                            self.store.set_shard_state(shard_id, state)

                # Update tqdm
                with self._lock:
                    if self._tqdm is not None:
                        self._tqdm.n = completed_tasks
                        self._tqdm.refresh()

                # Check for shards that need自愈
                self._check_自愈()

            except Exception as e:
                tqdm_std.write(f"Error updating progress: {e}")

            time.sleep(self.refresh_interval)

    def _check_自愈(self):
        """Check for shards that need to be 自愈ed."""
        shard_ids = self.store.get_all_shard_ids()
        current_time = time.time()

        for shard_id in shard_ids:
            state = self.store.get_shard_state(shard_id)
            if state is None:
                continue

            if state.status == ShardStatus.SUSPENDED:
                # Check if shard has been suspended for too long
                if current_time - state.last_updated > self.heal_timeout:
                    # Reset shard state to pending
                    new_state = ShardState(
                        status=ShardStatus.PENDING,
                        completed_tasks=0,
                        worker_id=None,
                        lease_expiry=0.0,
                        error_message=None
                    )
                    self.store.set_shard_state(shard_id, new_state)
                    tqdm_std.write(f"Healed shard {shard_id}")

    def start(self):
        """Start the distributed progress bar."""
        if self._running:
            return

        self._running = True
        # Initialize tqdm
        self._tqdm = tqdm_std(
            total=self.total_tasks,
            desc=self.description,
            **self.tqdm_kwargs
        )
        # Start update thread
        self._thread = Thread(target=self._update_progress, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the distributed progress bar."""
        if not self._running:
            return

        self._running = False
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            if self._tqdm is not None:
                self._tqdm.close()
                self._tqdm = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def get_monitoring_data(self) -> Dict[str, Any]:
        """Get monitoring data for the distributed progress bar."""
        shard_ids = self.store.get_all_shard_ids()
        shards = []
        total_completed = 0
        active_shards = 0
        failed_shards = 0

        for shard_id in shard_ids:
            metadata = self.store.get_shard_metadata(shard_id)
            state = self.store.get_shard_state(shard_id)
            if metadata is None or state is None:
                continue

            shard_data = {
                "shard_id": shard_id,
                "description": metadata.description,
                "total_tasks": metadata.total_tasks,
                "completed_tasks": state.completed_tasks,
                "status": state.status.value,
                "worker_id": state.worker_id,
                "lease_expiry": state.lease_expiry,
                "error_message": state.error_message,
                "last_updated": state.last_updated
            }
            shards.append(shard_data)

            if state.status == ShardStatus.COMPLETED:
                total_completed += state.completed_tasks
            elif state.status == ShardStatus.IN_PROGRESS:
                total_completed += state.completed_tasks
                active_shards += 1
            elif state.status == ShardStatus.FAILED:
                failed_shards += 1

        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": total_completed,
            "active_shards": active_shards,
            "failed_shards": failed_shards,
            "total_shards": len(shards),
            "shards": shards
        }


class DistributedTqdmWorker:
    """Worker node for distributed tqdm progress bar."""

    def __init__(self,
                 store: DistributedStore,
                 worker_id: str,
                 lease_duration: float = 30.0,
                 lease_renew_interval: float = 10.0):
        self.store = store
        self.worker_id = worker_id
        self.lease_duration = lease_duration
        self.lease_renew_interval = lease_renew_interval

        self._running = False
        self._current_shard_id: Optional[str] = None
        self._renew_thread: Optional[Thread] = None
        self._lock = Lock()

    def _renew_lease(self):
        """Renew the lease for the current shard."""
        while self._running and self._current_shard_id is not None:
            try:
                self.store.renew_lease(
                    self._current_shard_id,
                    self.worker_id,
                    self.lease_duration
                )
            except Exception as e:
                tqdm_std.write(f"Error renewing lease: {e}")
            time.sleep(self.lease_renew_interval)

    def acquire_shard(self) -> Optional[str]:
        """Acquire a pending shard to process."""
        if self._current_shard_id is not None:
            return self._current_shard_id

        try:
            shard_ids = self.store.get_all_shard_ids()
            for shard_id in shard_ids:
                state = self.store.get_shard_state(shard_id)
                if state is None:
                    continue

                if state.status == ShardStatus.PENDING:
                    # Try to acquire lease for this shard
                    if self.store.acquire_lease(
                        shard_id,
                        self.worker_id,
                        self.lease_duration
                    ):
                        # Update shard state to in progress
                        new_state = ShardState(
                            status=ShardStatus.IN_PROGRESS,
                            completed_tasks=0,
                            worker_id=self.worker_id,
                            lease_expiry=time.time() + self.lease_duration
                        )
                        self.store.set_shard_state(shard_id, new_state)

                        # Start lease renewal thread
                        self._current_shard_id = shard_id
                        self._running = True
                        self._renew_thread = Thread(
                            target=self._renew_lease,
                            daemon=True
                        )
                        self._renew_thread.start()

                        return shard_id

            return None
        except Exception as e:
            tqdm_std.write(f"Error acquiring shard: {e}")
            return None

    def update_shard_progress(self, completed_tasks: int):
        """Update the progress of the current shard."""
        if self._current_shard_id is None:
            raise TqdmError("No current shard acquired")

        try:
            state = self.store.get_shard_state(self._current_shard_id)
            if state is None:
                raise TqdmError(f"Shard {self._current_shard_id} not found")

            # Update shard state
            state.completed_tasks = completed_tasks
            state.last_updated = time.time()
            self.store.set_shard_state(self._current_shard_id, state)
        except Exception as e:
            raise TqdmError(f"Failed to update shard progress: {e}")

    def complete_shard(self):
        """Mark the current shard as completed."""
        if self._current_shard_id is None:
            raise TqdmError("No current shard acquired")

        try:
            state = self.store.get_shard_state(self._current_shard_id)
            if state is None:
                raise TqdmError(f"Shard {self._current_shard_id} not found")

            # Update shard state to completed
            state.status = ShardStatus.COMPLETED
            state.last_updated = time.time()
            self.store.set_shard_state(self._current_shard_id, state)

            # Release lease
            self.store.release_lease(self._current_shard_id, self.worker_id)

            # Stop renewal thread
            self._running = False
            if self._renew_thread is not None:
                self._renew_thread.join()

            self._current_shard_id = None
        except Exception as e:
            raise TqdmError(f"Failed to complete shard: {e}")

    def fail_shard(self, error_message: str):
        """Mark the current shard as failed."""
        if self._current_shard_id is None:
            raise TqdmError("No current shard acquired")

        try:
            state = self.store.get_shard_state(self._current_shard_id)
            if state is None:
                raise TqdmError(f"Shard {self._current_shard_id} not found")

            # Update shard state to failed
            state.status = ShardStatus.FAILED
            state.error_message = error_message
            state.last_updated = time.time()
            self.store.set_shard_state(self._current_shard_id, state)

            # Release lease
            self.store.release_lease(self._current_shard_id, self.worker_id)

            # Stop renewal thread
            self._running = False
            if self._renew_thread is not None:
                self._renew_thread.join()

            self._current_shard_id = None
        except Exception as e:
            raise TqdmError(f"Failed to fail shard: {e}")

    def release_shard(self):
        """Release the current shard without marking it as completed or failed."""
        if self._current_shard_id is None:
            return

        try:
            # Release lease
            self.store.release_lease(self._current_shard_id, self.worker_id)

            # Stop renewal thread
            self._running = False
            if self._renew_thread is not None:
                self._renew_thread.join()

            self._current_shard_id = None
        except Exception as e:
            tqdm_std.write(f"Error releasing shard: {e}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            # An exception occurred, mark shard as failed
            if self._current_shard_id is not None:
                self.fail_shard(str(exc_value))
        else:
            # No exception, mark shard as completed if it was acquired
            if self._current_shard_id is not None:
                self.complete_shard()
        # Release the shard in any case
        self.release_shard()


def distributed_tqdm(iterable, store, worker_id, **kwargs):
    """Decorator for distributed progress tracking of an iterable."""
    worker = DistributedTqdmWorker(store, worker_id, **kwargs)
    shard_id = worker.acquire_shard()
    if shard_id is None:
        return

    try:
        metadata = store.get_shard_metadata(shard_id)
        if metadata is None:
            raise TqdmError(f"Shard {shard_id} metadata not found")

        total = metadata.total_tasks
        completed = 0

        for item in iterable:
            yield item
            completed += 1
            worker.update_shard_progress(completed)

        worker.complete_shard()
    except Exception as e:
        worker.fail_shard(str(e))
        raise


# Export public API
__all__ = [
    'ShardStatus',
    'ShardMetadata',
    'ShardState',
    'DistributedStore',
    'RedisStore',
    'DistributedTqdmMaster',
    'DistributedTqdmWorker',
    'distributed_tqdm'
]
