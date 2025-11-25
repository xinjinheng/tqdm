from tqdm.distributed import DistributedTqdm, RedisStore
import time
import uuid
import threading
import random
import redis

print('Testing DistributedTqdm...')

# Start Redis client
r = redis.Redis(host='localhost', port=6379, db=0)

# Clear any existing data
r.flushdb()

# Create store
store = RedisStore(r)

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