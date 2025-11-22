"""Distributed progress bar implementation for tqdm."""
import time
import json
import msgpack
import zlib
from typing import Dict, List, Optional, Callable, Any
from threading import Thread, Lock
from dataclasses import dataclass
from enum import Enum

import redis
from .std import tqdm as std_tqdm

__all__ = ['DistributedTqdm', 'TaskShard', 'ShardStatus', 'DistributedMonitor']


class ShardStatus(Enum):
    """Status of a task shard."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SUSPENDED = "suspended"


@dataclass
class TaskShard:
    """Represents a shard of tasks."""
    shard_id: str
    start_index: int
    end_index: int
    status: ShardStatus = ShardStatus.PENDING
    worker_id: Optional[str] = None
    progress: float = 0.0
    last_updated: float = 0.0
    lease_expiry: float = 0.0


class DistributedMonitor(Thread):
    """Monitor for distributed progress bar."""
    def __init__(self, redis_client: redis.Redis, update_interval: float = 1.0):
        super().__init__(daemon=True)
        self.redis_client = redis_client
        self.update_interval = update_interval
        self._stop_event = Thread.Event()
        self._lock = Lock()
        self._callbacks = []

    def add_callback(self, callback: Callable[[Dict[str, TaskShard]], None]):
        """Add a callback to be called when shard statuses change."""
        with self._lock:
            self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[Dict[str, TaskShard]], None]):
        """Remove a callback."""
        with self._lock:
            self._callbacks.remove(callback)

    def stop(self):
        """Stop the monitor."""
        self._stop_event.set()

    def run(self):
        """Run the monitor."""
        while not self._stop_event.is_set():
            try:
                # Get all shard statuses
                shard_keys = self.redis_client.keys("tqdm:shard:*")
                shards = {}
                for key in shard_keys:
                    try:
                        shard_data = self.redis_client.get(key)
                        if shard_data:
                            shard_dict = msgpack.unpackb(zlib.decompress(shard_data))
                            shard = TaskShard(
                                shard_id=shard_dict["shard_id"],
                                start_index=shard_dict["start_index"],
                                end_index=shard_dict["end_index"],
                                status=ShardStatus(shard_dict["status"]),
                                worker_id=shard_dict.get("worker_id"),
                                progress=shard_dict.get("progress", 0.0),
                                last_updated=shard_dict.get("last_updated", 0.0),
                                lease_expiry=shard_dict.get("lease_expiry", 0.0)
                            )
                            shards[shard.shard_id] = shard
                    except Exception as e:
                        print(f"Error parsing shard {key}: {e}")

                # Call callbacks with updated shards
                with self._lock:
                    for callback in self._callbacks:
                        try:
                            callback(shards)
                        except Exception as e:
                            print(f"Error in callback: {e}")

                # Sleep for update interval
                self._stop_event.wait(self.update_interval)
            except Exception as e:
                print(f"Error in monitor: {e}")
                time.sleep(1.0)



class DistributedTqdm(std_tqdm):
    """Distributed progress bar implementation."""
    def __init__(
        self,
        iterable=None,
        total=None,
        shard_size: int = 1000,
        redis_url: str = "redis://localhost:6379/0",
        worker_id: Optional[str] = None,
        lease_duration: int = 30,
        update_interval: float = 1.0,
        **kwargs
    ):
        """
        Initialize a distributed progress bar.

        Args:
            iterable: Iterable object to iterate over.
            total: Total number of tasks.
            shard_size: Size of each task shard.
            redis_url: Redis connection URL.
            worker_id: Unique identifier for this worker.
            lease_duration: Duration of a worker lease in seconds.
            update_interval: Interval to update progress in seconds.
            **kwargs: Additional arguments to pass to tqdm.
        """
        # Initialize parent class with iterable=None to prevent premature iteration
        super().__init__(iterable=None, total=total, **kwargs)
        
        # Determine total number of tasks
        if total is not None:
            self.total = total
        elif iterable is not None:
            try:
                self.total = len(iterable)
            except (TypeError, AttributeError):
                self.total = None
        else:
            self.total = None
        
        if self.total is None:
            raise ValueError("Either iterable with known length or total must be provided")

        self.shard_size = shard_size
        self.redis_url = redis_url
        self.worker_id = worker_id or f"worker_{time.time_ns()}"
        self.lease_duration = lease_duration
        self.update_interval = update_interval

        # Initialize Redis client
        self.redis_client = redis.from_url(redis_url)

        # Create task shards
        self.num_shards = (self.total + shard_size - 1) // shard_size
        self.shards = {}
        for i in range(self.num_shards):
            shard_id = f"shard_{i}"
            start_index = i * shard_size
            end_index = min((i + 1) * shard_size, self.total)
            shard = TaskShard(shard_id=shard_id, start_index=start_index, end_index=end_index)
            self.shards[shard_id] = shard
            # Store initial shard state in Redis
            self._store_shard(shard)

        # Initialize progress
        self.n = 0
        self.last_update_time = 0.0
        self._current_shard: Optional[TaskShard] = None
        self._lease_thread: Optional[Thread] = None
        self._stop_event = Thread.Event()

        # Initialize monitor
        self.monitor = DistributedMonitor(self.redis_client, update_interval=update_interval)
        self.monitor.add_callback(self._on_shard_update)
        self.monitor.start()

    def _store_shard(self, shard: TaskShard):
        """Store shard state in Redis."""
        shard_dict = {
            "shard_id": shard.shard_id,
            "start_index": shard.start_index,
            "end_index": shard.end_index,
            "status": shard.status.value,
            "worker_id": shard.worker_id,
            "progress": shard.progress,
            "last_updated": shard.last_updated,
            "lease_expiry": shard.lease_expiry
        }
        data = zlib.compress(msgpack.packb(shard_dict))
        self.redis_client.set(f"tqdm:{shard.shard_id}", data)

    def _get_shard(self, shard_id: str) -> Optional[TaskShard]:
        """Get shard state from Redis."""
        shard_data = self.redis_client.get(f"tqdm:{shard_id}")
        if shard_data:
            try:
                shard_dict = msgpack.unpackb(zlib.decompress(shard_data))
                return TaskShard(
                    shard_id=shard_dict["shard_id"],
                    start_index=shard_dict["start_index"],
                    end_index=shard_dict["end_index"],
                    status=ShardStatus(shard_dict["status"]),
                    worker_id=shard_dict.get("worker_id"),
                    progress=shard_dict.get("progress", 0.0),
                    last_updated=shard_dict.get("last_updated", 0.0),
                    lease_expiry=shard_dict.get("lease_expiry", 0.0)
                )
            except Exception as e:
                print(f"Error parsing shard {shard_id}: {e}")
        return None

    def _acquire_shard(self) -> Optional[TaskShard]:
        """Acquire a pending shard."""
        # Find a pending shard
        for shard_id in self.shards:
            shard = self._get_shard(shard_id)
            if shard and shard.status == ShardStatus.PENDING:
                # Try to acquire the shard with a lease
                current_time = time.time()
                new_lease_expiry = current_time + self.lease_duration
                
                # Use Redis transaction to ensure atomic acquisition
                pipe = self.redis_client.pipeline()
                pipe.watch(f"tqdm:{shard_id}")
                
                # Recheck shard status after watching
                shard = self._get_shard(shard_id)
                if not shard or shard.status != ShardStatus.PENDING:
                    pipe.unwatch()
                    continue
                
                # Update shard status and lease
                shard.status = ShardStatus.PROCESSING
                shard.worker_id = self.worker_id
                shard.lease_expiry = new_lease_expiry
                
                pipe.multi()
                self._store_shard(shard)
                pipe.execute()
                
                return shard
        return None

    def _renew_lease(self):
        """Renew the lease for the current shard."""
        while not self._stop_event.is_set():
            if self._current_shard:
                current_time = time.time()
                if current_time < self._current_shard.lease_expiry - 5:  # Renew 5 seconds before expiry
                    time.sleep(1.0)
                    continue
                
                # Get the latest shard state
                latest_shard = self._get_shard(self._current_shard.shard_id)
                if not latest_shard or latest_shard.worker_id != self.worker_id:
                    # Shard was taken by another worker
                    self._current_shard = None
                    break
                
                # Renew the lease
                new_lease_expiry = current_time + self.lease_duration
                latest_shard.lease_expiry = new_lease_expiry
                self._store_shard(latest_shard)
                self._current_shard = latest_shard
            
            time.sleep(1.0)

    def _on_shard_update(self, shards: Dict[str, TaskShard]):
        """Update progress when shard statuses change."""
        # Calculate total progress
        total_completed = 0
        for shard in shards.values():
            if shard.status == ShardStatus.COMPLETED:
                total_completed += shard.end_index - shard.start_index
            elif shard.status == ShardStatus.PROCESSING:
                total_completed += int((shard.end_index - shard.start_index) * shard.progress)
        
        self.n = total_completed
        
        # Update display if enough time has passed
        current_time = time.time()
        if current_time - self.last_update_time >= self.update_interval:
            self._update_display()
            self.last_update_time = current_time

    def _update_display(self):
        """Update the progress display using tqdm's built-in logic."""
        self.refresh()

    def update(self, n: int = 1):
        """Update progress by n tasks."""
        if self._stop_event.is_set():
            return
        
        # Acquire a shard if not already working on one
        if not self._current_shard:
            self._current_shard = self._acquire_shard()
            if not self._current_shard:
                # No more shards to process
                return
            
            # Start lease renewal thread
            if not self._lease_thread or not self._lease_thread.is_alive():
                self._lease_thread = Thread(target=self._renew_lease, daemon=True)
                self._lease_thread.start()
        
        # Update progress for current shard
        shard_size = self._current_shard.end_index - self._current_shard.start_index
        self._current_shard.progress = min(1.0, (self._current_shard.progress * shard_size + n) / shard_size)
        self._current_shard.last_updated = time.time()
        self._store_shard(self._current_shard)
        
        # Check if shard is completed
        if self._current_shard.progress >= 1.0:
            self._current_shard.status = ShardStatus.COMPLETED
            self._store_shard(self._current_shard)
            self._current_shard = None
        
        # Call parent class update to refresh display
        super().update(n)

    def close(self):
        """Close the progress bar."""
        self._stop_event.set()
        if self._lease_thread and self._lease_thread.is_alive():
            self._lease_thread.join()
        self.monitor.stop()
        if self.monitor.is_alive():
            self.monitor.join()
        print()  # New line after progress bar

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __iter__(self):
        """Iterate over tasks."""
        while True:
            # Acquire a shard
            shard = self._acquire_shard()
            if not shard:
                # Check if all shards are completed or there are no more available shards
                all_completed = True
                any_available = False
                for shard_id in self.shards:
                    shard_status = self._get_shard(shard_id)
                    if shard_status:
                        if shard_status.status != ShardStatus.COMPLETED:
                            all_completed = False
                            if shard_status.status == ShardStatus.PENDING:
                                any_available = True
                                break
                if all_completed:
                    break  # No more shards to process
                elif not any_available:
                    # No pending shards available, wait and retry
                    time.sleep(0.5)
                    continue
                else:
                    # Some shards are pending but couldn't be acquired, wait and retry
                    time.sleep(0.1)
                    continue
            
            # Start lease renewal thread
            if not self._lease_thread or not self._lease_thread.is_alive():
                self._lease_thread = Thread(target=self._renew_lease, daemon=True)
                self._lease_thread.start()
            
            # Iterate over tasks in the shard
            start = shard.start_index
            end = shard.end_index
            progress = int(shard.progress * (end - start))
            
            for i in range(start + progress, end):
                yield i
                self.update(1)
            
            # Mark shard as completed
            shard.status = ShardStatus.COMPLETED
            self._store_shard(shard)
            # Update current shard to None to allow acquiring new shards
            self._current_shard = None
            # Check if all shards are completed after processing current shard
            all_completed = True
            for shard_id in self.shards:
                shard_status = self._get_shard(shard_id)
                if shard_status and shard_status.status != ShardStatus.COMPLETED:
                    all_completed = False
                    break
            if all_completed:
                break  # No more shards to process


def trange_distributed(total: int, **kwargs):
    """Distributed version of trange."""
    return DistributedTqdm(range(total), **kwargs)