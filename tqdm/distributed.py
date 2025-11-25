"""
Distributed progress tracking for tqdm.

This module provides robust and scalable progress tracking for distributed tasks,
addressing issues like network instability, node failures, and large task scales.
"""

import time
import json
import zlib
import threading
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

__author__ = {"github.com/": ["your_username"]}
__all__ = [
    'DistributedTqdm', 'TaskShard', 'ShardStatus', 'NodeStatus',
    'DistributedStore', 'RedisStore', 'TaskLease'
]


class ShardStatus(Enum):
    """Status of a task shard."""
    PENDING = "pending"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SUSPENDED = "suspended"


class NodeStatus(Enum):
    """Status of a worker node."""
    ALIVE = "alive"
    DEAD = "dead"
    UNKNOWN = "unknown"


@dataclass
class TaskShard:
    """Represents a shard of tasks."""
    shard_id: str
    status: ShardStatus = ShardStatus.PENDING
    node_id: Optional[str] = None
    progress: float = 0.0  # 0.0 to 1.0
    total_tasks: int = 0
    completed_tasks: int = 0
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    last_updated: float = field(default_factory=time.time)
    version: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'shard_id': self.shard_id,
            'status': self.status.value,
            'node_id': self.node_id,
            'progress': self.progress,
            'total_tasks': self.total_tasks,
            'completed_tasks': self.completed_tasks,
            'started_at': self.started_at,
            'completed_at': self.completed_at,
            'last_updated': self.last_updated,
            'version': self.version
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskShard':
        """Create from dictionary."""
        return cls(
            shard_id=data['shard_id'],
            status=ShardStatus(data['status']),
            node_id=data.get('node_id'),
            progress=data.get('progress', 0.0),
            total_tasks=data.get('total_tasks', 0),
            completed_tasks=data.get('completed_tasks', 0),
            started_at=data.get('started_at'),
            completed_at=data.get('completed_at'),
            last_updated=data.get('last_updated', time.time()),
            version=data.get('version', 0)
        )


@dataclass
class TaskLease:
    """Represents a lease for a worker node to process a shard."""
    lease_id: str
    shard_id: str
    node_id: str
    expires_at: float
    created_at: float = field(default_factory=time.time)

    def is_expired(self) -> bool:
        """Check if lease is expired."""
        return time.time() > self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'lease_id': self.lease_id,
            'shard_id': self.shard_id,
            'node_id': self.node_id,
            'expires_at': self.expires_at,
            'created_at': self.created_at
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskLease':
        """Create from dictionary."""
        return cls(
            lease_id=data['lease_id'],
            shard_id=data['shard_id'],
            node_id=data['node_id'],
            expires_at=data['expires_at'],
            created_at=data.get('created_at', time.time())
        )


class DistributedStore(ABC):
    """Abstract base class for distributed state storage."""

    @abstractmethod
    def get_shard(self, shard_id: str) -> Optional[TaskShard]:
        """Get a shard by ID."""
        pass

    @abstractmethod
    def set_shard(self, shard: TaskShard) -> bool:
        """Set a shard's state."""
        pass

    @abstractmethod
    def get_all_shards(self) -> List[TaskShard]:
        """Get all shards."""
        pass

    @abstractmethod
    def get_shards_by_status(self, status: ShardStatus) -> List[TaskShard]:
        """Get shards by status."""
        pass

    @abstractmethod
    def acquire_lease(self, shard_id: str, node_id: str, ttl: int = 30) -> Optional[TaskLease]:
        """Acquire a lease for a shard."""
        pass

    @abstractmethod
    def renew_lease(self, lease_id: str, ttl: int = 30) -> bool:
        """Renew a lease."""
        pass

    @abstractmethod
    def release_lease(self, lease_id: str) -> bool:
        """Release a lease."""
        pass

    @abstractmethod
    def get_lease(self, lease_id: str) -> Optional[TaskLease]:
        """Get a lease by ID."""
        pass

    @abstractmethod
    def get_node_leases(self, node_id: str) -> List[TaskLease]:
        """Get all leases for a node."""
        pass

    @abstractmethod
    def get_expired_leases(self) -> List[TaskLease]:
        """Get all expired leases."""
        pass

    @abstractmethod
    def set_node_heartbeat(self, node_id: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Set a node's heartbeat."""
        pass

    @abstractmethod
    def get_node_heartbeat(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Get a node's heartbeat."""
        pass

    @abstractmethod
    def get_all_nodes(self) -> List[str]:
        """Get all nodes that have sent a heartbeat recently."""
        pass

    @abstractmethod
    def get_node_status(self, node_id: str, max_heartbeat_age: int = 60) -> NodeStatus:
        """Get a node's status based on heartbeat."""
        pass


class RedisStore(DistributedStore):
    """Redis implementation of distributed state storage."""

    def __init__(self, redis_client: Optional[Any] = None, prefix: str = 'tqdm_distributed:'):
        """Initialize RedisStore."""
        import redis
        self.redis_client = redis_client or redis.Redis()
        self.prefix = prefix
        self.shard_key_pattern = f'{prefix}shard:*'
        self.lease_key_pattern = f'{prefix}lease:*'
        self.node_key_pattern = f'{prefix}node:*'

    def _shard_key(self, shard_id: str) -> str:
        """Get Redis key for a shard."""
        return f'{self.prefix}shard:{shard_id}'

    def _lease_key(self, lease_id: str) -> str:
        """Get Redis key for a lease."""
        return f'{self.prefix}lease:{lease_id}'

    def _node_key(self, node_id: str) -> str:
        """Get Redis key for a node."""
        return f'{self.prefix}node:{node_id}'

    def _compress_data(self, data: Dict[str, Any]) -> bytes:
        """Compress data using zlib."""
        json_str = json.dumps(data)
        return zlib.compress(json_str.encode('utf-8'))

    def _decompress_data(self, compressed_data: bytes) -> Dict[str, Any]:
        """Decompress data using zlib."""
        json_str = zlib.decompress(compressed_data).decode('utf-8')
        return json.loads(json_str)

    def get_shard(self, shard_id: str) -> Optional[TaskShard]:
        """Get a shard by ID."""
        key = self._shard_key(shard_id)
        data = self.redis_client.get(key)
        if data:
            try:
                decompressed = self._decompress_data(data)
                return TaskShard.from_dict(decompressed)
            except Exception:
                return None
        return None

    def set_shard(self, shard: TaskShard) -> bool:
        """Set a shard's state."""
        key = self._shard_key(shard.shard_id)
        shard.version += 1
        shard.last_updated = time.time()
        data = self._compress_data(shard.to_dict())
        return self.redis_client.set(key, data)

    def get_all_shards(self) -> List[TaskShard]:
        """Get all shards."""
        shards = []
        for key in self.redis_client.keys(self.shard_key_pattern):
            try:
                data = self.redis_client.get(key)
                if data:
                    decompressed = self._decompress_data(data)
                    shards.append(TaskShard.from_dict(decompressed))
            except Exception:
                continue
        return shards

    def get_shards_by_status(self, status: ShardStatus) -> List[TaskShard]:
        """Get shards by status."""
        all_shards = self.get_all_shards()
        return [shard for shard in all_shards if shard.status == status]

    def acquire_lease(self, shard_id: str, node_id: str, ttl: int = 30) -> Optional[TaskLease]:
        """Acquire a lease for a shard."""
        # Check if shard exists and is available
        shard = self.get_shard(shard_id)
        if not shard or shard.status != ShardStatus.PENDING:
            return None

        # Generate lease ID
        lease_id = f'{shard_id}:{node_id}:{int(time.time())}'
        expires_at = time.time() + ttl
        lease = TaskLease(lease_id, shard_id, node_id, expires_at)

        # Set lease in Redis with TTL
        key = self._lease_key(lease_id)
        data = self._compress_data(lease.to_dict())
        if self.redis_client.setex(key, ttl, data):
            # Update shard status to ASSIGNED
            shard.status = ShardStatus.ASSIGNED
            shard.node_id = node_id
            shard.started_at = time.time()
            self.set_shard(shard)
            return lease
        return None

    def renew_lease(self, lease_id: str, ttl: int = 30) -> bool:
        """Renew a lease."""
        key = self._lease_key(lease_id)
        lease = self.get_lease(lease_id)
        if not lease or lease.is_expired():
            return False

        # Update lease expiration
        lease.expires_at = time.time() + ttl
        data = self._compress_data(lease.to_dict())
        return self.redis_client.setex(key, ttl, data)

    def release_lease(self, lease_id: str) -> bool:
        """Release a lease."""
        key = self._lease_key(lease_id)
        return self.redis_client.delete(key) > 0

    def get_lease(self, lease_id: str) -> Optional[TaskLease]:
        """Get a lease by ID."""
        key = self._lease_key(lease_id)
        data = self.redis_client.get(key)
        if data:
            try:
                decompressed = self._decompress_data(data)
                return TaskLease.from_dict(decompressed)
            except Exception:
                return None
        return None

    def get_node_leases(self, node_id: str) -> List[TaskLease]:
        """Get all leases for a node."""
        leases = []
        for key in self.redis_client.keys(self.lease_key_pattern):
            try:
                data = self.redis_client.get(key)
                if data:
                    decompressed = self._decompress_data(data)
                    lease = TaskLease.from_dict(decompressed)
                    if lease.node_id == node_id:
                        leases.append(lease)
            except Exception:
                continue
        return leases

    def get_expired_leases(self) -> List[TaskLease]:
        """Get all expired leases."""
        all_leases = []
        for key in self.redis_client.keys(self.lease_key_pattern):
            try:
                data = self.redis_client.get(key)
                if data:
                    decompressed = self._decompress_data(data)
                    lease = TaskLease.from_dict(decompressed)
                    all_leases.append(lease)
            except Exception:
                continue
        return [lease for lease in all_leases if lease.is_expired()]

    def set_node_heartbeat(self, node_id: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Set a node's heartbeat."""
        key = self._node_key(node_id)
        heartbeat_data = {
            'timestamp': time.time(),
            'metadata': metadata or {}
        }
        # Set heartbeat with TTL of 2 minutes (longer than typical lease TTL)
        return self.redis_client.setex(key, 120, json.dumps(heartbeat_data))

    def get_node_heartbeat(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Get a node's heartbeat."""
        key = self._node_key(node_id)
        data = self.redis_client.get(key)
        if data:
            try:
                return json.loads(data.decode('utf-8'))
            except Exception:
                return None
        return None

    def get_all_nodes(self) -> List[str]:
        """Get all nodes that have sent a heartbeat recently."""
        nodes = []
        for key in self.redis_client.keys(self.node_key_pattern):
            try:
                # Extract node ID from key
                node_id = key.decode('utf-8').split(':', 2)[2]
                nodes.append(node_id)
            except Exception:
                continue
        return nodes

    def get_node_status(self, node_id: str, max_heartbeat_age: int = 60) -> NodeStatus:
        """Get a node's status based on heartbeat."""
        heartbeat = self.get_node_heartbeat(node_id)
        if not heartbeat:
            return NodeStatus.UNKNOWN
        age = time.time() - heartbeat['timestamp']
        return NodeStatus.ALIVE if age <= max_heartbeat_age else NodeStatus.DEAD


class DistributedTqdm:
    """Distributed progress bar for tqdm."""

    def __init__(self,
                 total_shards: int,
                 shard_size: int,
                 store: DistributedStore,
                 node_id: Optional[str] = None,
                 update_interval: float = 1.0,
                 max_lease_ttl: int = 30,
                 max_heartbeat_interval: int = 10,
                 **tqdm_kwargs):
        """Initialize DistributedTqdm."""
        from .auto import tqdm as tqdm_auto

        self.total_shards = total_shards
        self.shard_size = shard_size
        self.total_tasks = total_shards * shard_size
        self.store = store
        self.node_id = node_id or f'node_{int(time.time())}_{threading.get_ident()}'
        self.update_interval = update_interval
        self.max_lease_ttl = max_lease_ttl
        self.max_heartbeat_interval = max_heartbeat_interval
        self.tqdm_kwargs = tqdm_kwargs

        # Initialize tqdm progress bar
        self.pbar = tqdm_auto(total=self.total_tasks, **tqdm_kwargs)

        # Internal state
        self._last_update = time.time()
        self._last_heartbeat = time.time()
        self._current_lease: Optional[TaskLease] = None
        self._current_shard: Optional[TaskShard] = None
        self._running = True
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

        # Initialize shards if not already present
        self._initialize_shards()

    def _initialize_shards(self) -> None:
        """Initialize task shards in the store if not already present."""
        existing_shards = self.store.get_all_shards()
        if len(existing_shards) >= self.total_shards:
            return

        # Create missing shards
        for i in range(self.total_shards):
            shard_id = f'shard_{i}'
            if not self.store.get_shard(shard_id):
                shard = TaskShard(
                    shard_id=shard_id,
                    total_tasks=self.shard_size,
                    completed_tasks=0,
                    progress=0.0
                )
                self.store.set_shard(shard)

    def _heartbeat_loop(self) -> None:
        """Background thread to send heartbeats and renew leases."""
        while self._running:
            current_time = time.time()

            # Send heartbeat if needed
            if current_time - self._last_heartbeat >= self.max_heartbeat_interval:
                self.store.set_node_heartbeat(self.node_id)
                self._last_heartbeat = current_time

            # Renew current lease if needed
            if self._current_lease:
                # Renew lease halfway before expiration
                time_until_expiry = self._current_lease.expires_at - current_time
                if time_until_expiry <= self.max_lease_ttl / 2:
                    self.store.renew_lease(self._current_lease.lease_id, self.max_lease_ttl)

            time.sleep(1.0)

    def _update_progress(self) -> None:
        """Update progress bar based on current shard states."""
        current_time = time.time()
        if current_time - self._last_update < self.update_interval:
            return

        # Get all shards
        shards = self.store.get_all_shards()

        # Calculate total completed tasks and filter out suspicious shards
        total_completed = 0
        healthy_shards = []
        for shard in shards:
            if shard.status == ShardStatus.COMPLETED:
                total_completed += shard.completed_tasks
                healthy_shards.append(shard)
            elif shard.status == ShardStatus.RUNNING:
                # Check if shard's node is alive
                node_status = self.store.get_node_status(shard.node_id)
                if node_status == NodeStatus.ALIVE:
                    total_completed += shard.completed_tasks
                    healthy_shards.append(shard)

        # Update progress bar
        self.pbar.update(total_completed - self.pbar.n)

        # Check for expired leases and update shard statuses
        self._handle_expired_leases()

        # Update ETA based on historical progress
        self._update_eta(healthy_shards, current_time)

        # Dynamically adjust update interval
        self._adjust_update_interval(total_completed, current_time)

        self._last_update = current_time

    def _handle_expired_leases(self) -> None:
        """Handle expired leases and reset corresponding shards."""
        expired_leases = self.store.get_expired_leases()
        for lease in expired_leases:
            # Get the shard for this lease
            shard = self.store.get_shard(lease.shard_id)
            if shard and shard.status in [ShardStatus.ASSIGNED, ShardStatus.RUNNING]:
                # Reset shard to pending
                shard.status = ShardStatus.PENDING
                shard.node_id = None
                # Don't reset progress to allow for possible recovery
                self.store.set_shard(shard)
            # Release the expired lease
            self.store.release_lease(lease.lease_id)

    def get_next_shard(self) -> Optional[TaskShard]:
        """Get the next available shard to process."""
        # Release current lease if any
        if self._current_lease:
            self.store.release_lease(self._current_lease.lease_id)
            self._current_lease = None
            self._current_shard = None

        # Get pending shards
        pending_shards = self.store.get_shards_by_status(ShardStatus.PENDING)
        if not pending_shards:
            return None

        # Try to acquire lease for the first pending shard
        shard = pending_shards[0]
        lease = self.store.acquire_lease(shard.shard_id, self.node_id, self.max_lease_ttl)
        if lease:
            self._current_lease = lease
            self._current_shard = shard
            # Update shard status to RUNNING
            shard.status = ShardStatus.RUNNING
            self.store.set_shard(shard)
            return shard

        return None

    def update_shard_progress(self, completed_tasks: int) -> None:
        """Update progress for the current shard."""
        if not self._current_shard:
            raise ValueError("No current shard being processed")

        # Update shard state
        self._current_shard.completed_tasks = completed_tasks
        self._current_shard.progress = completed_tasks / self._current_shard.total_tasks
        self.store.set_shard(self._current_shard)

        # Update progress bar
        self._update_progress()

    def complete_shard(self) -> None:
        """Mark the current shard as completed."""
        if not self._current_shard or not self._current_lease:
            raise ValueError("No current shard being processed")

        # Update shard state
        self._current_shard.status = ShardStatus.COMPLETED
        self._current_shard.completed_tasks = self._current_shard.total_tasks
        self._current_shard.progress = 1.0
        self._current_shard.completed_at = time.time()
        self.store.set_shard(self._current_shard)

        # Release lease
        self.store.release_lease(self._current_lease.lease_id)
        self._current_lease = None
        self._current_shard = None

        # Update progress bar
        self._update_progress()

    def mark_shard_failed(self, reason: Optional[str] = None) -> None:
        """Mark the current shard as failed."""
        if not self._current_shard or not self._current_lease:
            raise ValueError("No current shard being processed")

        # Update shard state
        self._current_shard.status = ShardStatus.FAILED
        # Add failure reason to metadata if supported
        self.store.set_shard(self._current_shard)

        # Release lease
        self.store.release_lease(self._current_lease.lease_id)
        self._current_lease = None
        self._current_shard = None

        # Update progress bar
        self._update_progress()

    def _update_eta(self, healthy_shards: List[TaskShard], current_time: float) -> None:
        """Update ETA based on historical progress."""
        if not healthy_shards:
            return

        # Calculate total progress and time elapsed
        total_progress = sum(shard.progress for shard in healthy_shards)
        num_completed_shards = sum(1 for shard in healthy_shards if shard.status == ShardStatus.COMPLETED)
        num_running_shards = len(healthy_shards) - num_completed_shards

        # Calculate average time per shard
        total_time = 0.0
        num_timed_shards = 0
        for shard in healthy_shards:
            if shard.started_at:
                if shard.completed_at:
                    # Completed shard
                    shard_time = shard.completed_at - shard.started_at
                    total_time += shard_time
                    num_timed_shards += 1
                else:
                    # Running shard
                    shard_time = current_time - shard.started_at
                    total_time += shard_time
                    num_timed_shards += 1

        if num_timed_shards == 0:
            return

        average_shard_time = total_time / num_timed_shards
        remaining_shards = self.total_shards - num_completed_shards
        estimated_remaining_time = remaining_shards * average_shard_time

        # Update ETA in progress bar
        if hasattr(self.pbar, 'eta'):
            self.pbar.eta = estimated_remaining_time

    def _adjust_update_interval(self, total_completed: int, current_time: float) -> None:
        """Dynamically adjust update interval based on progress and system load."""
        progress = total_completed / self.total_tasks if self.total_tasks > 0 else 0.0

        # Adjust update interval based on progress
        if progress < 0.1:
            # Early stage, update more frequently
            new_interval = 0.5
        elif progress < 0.5:
            # Middle stage, moderate update frequency
            new_interval = 1.0
        elif progress < 0.9:
            # Late stage, update less frequently
            new_interval = 2.0
        else:
            # Final stage, update more frequently again
            new_interval = 0.5

        # Limit update interval between 0.1 and 5.0 seconds
        self.update_interval = max(0.1, min(5.0, new_interval))

    def get_monitoring_data(self) -> Dict[str, Any]:
        """Get monitoring data about the distributed task."""
        shards = self.store.get_all_shards()
        nodes = self.store.get_all_nodes()

        # Calculate stats
        completed_shards = sum(1 for shard in shards if shard.status == ShardStatus.COMPLETED)
        running_shards = sum(1 for shard in shards if shard.status == ShardStatus.RUNNING)
        pending_shards = sum(1 for shard in shards if shard.status == ShardStatus.PENDING)
        failed_shards = sum(1 for shard in shards if shard.status == ShardStatus.FAILED)

        # Get node statuses
        node_statuses = {node: self.store.get_node_status(node) for node in nodes}

        # Calculate additional metrics
        total_completed_tasks = sum(shard.completed_tasks for shard in shards)
        progress = total_completed_tasks / self.total_tasks if self.total_tasks > 0 else 0.0

        return {
            'total_shards': self.total_shards,
            'total_tasks': self.total_tasks,
            'completed_shards': completed_shards,
            'running_shards': running_shards,
            'pending_shards': pending_shards,
            'failed_shards': failed_shards,
            'total_completed_tasks': total_completed_tasks,
            'progress': progress,
            'shards': [shard.to_dict() for shard in shards],
            'nodes': node_statuses,
            'current_node_id': self.node_id,
            'update_interval': self.update_interval
        }

    def close(self) -> None:
        """Close the progress bar and cleanup."""
        self._running = False
        if self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=5.0)
        # Release current lease if any
        if self._current_lease:
            self.store.release_lease(self._current_lease.lease_id)
        self.pbar.close()

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager."""
        self.close()
        if exc_type is not None:
            # If there was an exception, mark current shard as failed
            if self._current_shard:
                self.mark_shard_failed(str(exc_val))
            return False  # Re-raise exception
        return True


# Example usage:
"""
# On main node (progress display)
if __name__ == "__main__":
    import time
    from tqdm.distributed import DistributedTqdm, RedisStore

    # Initialize Redis store
    store = RedisStore()

    # Create distributed progress bar
    with DistributedTqdm(total_shards=100, shard_size=1000, store=store) as pbar:
        # Monitor progress indefinitely
        while True:
            time.sleep(1.0)
            # Check if all shards are completed
            monitoring_data = pbar.get_monitoring_data()
            if monitoring_data['completed_shards'] == 100:
                break

# On worker nodes (task processing)
if __name__ == "__main__":
    import time
    from tqdm.distributed import DistributedTqdm, RedisStore

    # Initialize Redis store
    store = RedisStore()

    # Create distributed progress bar (worker mode)
    with DistributedTqdm(total_shards=100, shard_size=1000, store=store) as pbar:
        while True:
            # Get next shard to process
            shard = pbar.get_next_shard()
            if not shard:
                break  # No more shards

            # Process tasks in the shard
            for i in range(shard.total_tasks):
                # Simulate task processing
                time.sleep(0.001)
                # Update progress every 100 tasks
                if (i + 1) % 100 == 0:
                    pbar.update_shard_progress(i + 1)

            # Mark shard as completed
            pbar.complete_shard()
"""