from tqdm.distributed import DistributedTqdm, DistributedStore, TaskShard, ShardStatus, NodeStatus, TaskLease
import time
import uuid
import threading
import random
from typing import Dict, List, Optional, Any
from enum import Enum
import json
import gzip
import base64

# Mock distributed store implementation
class MockDistributedStore(DistributedStore):
    def __init__(self):
        self.shards: Dict[str, TaskShard] = {}
        self.leases: Dict[str, TaskLease] = {}
        self.nodes: Dict[str, float] = {}
        self.lock = threading.Lock()

    def get_shard(self, shard_id: str) -> Optional[TaskShard]:
        with self.lock:
            return self.shards.get(shard_id)

    def set_shard(self, shard: TaskShard) -> None:
        with self.lock:
            self.shards[shard.shard_id] = shard

    def get_all_shards(self) -> List[TaskShard]:
        with self.lock:
            return list(self.shards.values())

    def get_pending_shards(self) -> List[TaskShard]:
        with self.lock:
            return [shard for shard in self.shards.values() if shard.status == ShardStatus.PENDING]

    def acquire_lease(self, shard_id: str, node_id: str, duration: int = 60) -> Optional[str]:
        with self.lock:
            shard = self.shards.get(shard_id)
            if not shard or shard.status != ShardStatus.PENDING:
                return None

            # Check if there's an existing lease for this shard
            existing_lease = None
            for lease_id, lease in self.leases.items():
                if lease.shard_id == shard_id and not self._is_lease_expired(lease):
                    existing_lease = lease_id
                    break

            if existing_lease:
                return None

            # Create new lease
            lease_id = str(uuid.uuid4())
            lease = TaskLease(
                lease_id=lease_id,
                shard_id=shard_id,
                node_id=node_id,
                created_at=time.time(),
                expires_at=time.time() + duration
            )
            self.leases[lease_id] = lease

            # Update shard status
            shard.status = ShardStatus.ASSIGNED
            shard.node_id = node_id
            self.shards[shard_id] = shard

            return lease_id

    def renew_lease(self, lease_id: str, duration: int = 60) -> bool:
        with self.lock:
            lease = self.leases.get(lease_id)
            if not lease or self._is_lease_expired(lease):
                return False

            lease.expires_at = time.time() + duration
            self.leases[lease_id] = lease
            return True

    def release_lease(self, lease_id: str) -> None:
        with self.lock:
            if lease_id in self.leases:
                del self.leases[lease_id]

    def get_expired_leases(self) -> List[TaskLease]:
        with self.lock:
            return [lease for lease in self.leases.values() if self._is_lease_expired(lease)]

    def update_node_heartbeat(self, node_id: str) -> None:
        with self.lock:
            self.nodes[node_id] = time.time()

    def get_node_status(self, node_id: str) -> NodeStatus:
        with self.lock:
            last_heartbeat = self.nodes.get(node_id)
            if last_heartbeat and time.time() - last_heartbeat < 10:
                return NodeStatus.ALIVE
            return NodeStatus.DEAD

    def get_all_nodes(self) -> List[str]:
        with self.lock:
            return list(self.nodes.keys())

    def _is_lease_expired(self, lease: TaskLease) -> bool:
        return time.time() > lease.expires_at

print('Testing DistributedTqdm with mock store...')

# Create mock store
store = MockDistributedStore()

# Create main node
main_node = DistributedTqdm(total_tasks=1000, total_shards=10, node_id='main', store=store, is_main=True)

# Create worker nodes
workers = []

def worker_func(node_id):
    worker = DistributedTqdm(total_tasks=1000, total_shards=10, node_id=node_id, store=store, is_main=False)
    while not worker.is_done():
        # Try to acquire a shard
        shard = worker.acquire_shard()
        if shard:
            # Simulate processing tasks
            for i in range(shard.total_tasks):
                time.sleep(0.01)
                # Update progress
                worker.update_shard_progress(shard.shard_id, i + 1)
            # Mark shard as completed
            worker.complete_shard(shard.shard_id)
        else:
            # No shards available, wait
            time.sleep(0.1)

# Create 3 workers
for i in range(3):
    t = threading.Thread(target=worker_func, args=(f'worker-{i}',))
    t.daemon = True
    t.start()
    workers.append(t)

# Run main node progress loop
try:
    while not main_node.is_done():
        main_node._update_progress()
        time.sleep(0.1)
except KeyboardInterrupt:
    pass

print('Done!')