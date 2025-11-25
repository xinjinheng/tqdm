"""
Example of using distributed tqdm for large-scale distributed tasks.
"""
import time
import random
import redis
from multiprocessing import Process
from tqdm import distributed


# Configuration
REDIS_HOST = 'localhost'
REDIS_PORT = 6379
REDIS_DB = 0
TOTAL_SHARDS = 10
SHARD_SIZE = 100
LEASE_DURATION = 30.0
LEASE_RENEW_INTERVAL = 10.0
REFRESH_INTERVAL = 1.0
HEAL_TIMEOUT = 60.0


def worker_process(worker_id):
    """Worker process that processes a shard of tasks."""
    try:
        # Connect to Redis
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=False
        )
        store = distributed.RedisStore(redis_client)

        # Create worker
        worker = distributed.DistributedTqdmWorker(
            store=store,
            worker_id=worker_id,
            lease_duration=LEASE_DURATION,
            lease_renew_interval=LEASE_RENEW_INTERVAL
        )

        # Acquire a shard
        shard_id = worker.acquire_shard()
        if shard_id is None:
            print(f"Worker {worker_id}: No shards available")
            return

        print(f"Worker {worker_id}: Acquired shard {shard_id}")

        # Simulate task processing
        for i in range(SHARD_SIZE):
            # Simulate some work
            time.sleep(random.uniform(0.01, 0.1))
            # Update progress
            worker.update_shard_progress(i + 1)

        # Complete the shard
        worker.complete_shard()
        print(f"Worker {worker_id}: Completed shard {shard_id}")

    except Exception as e:
        print(f"Worker {worker_id}: Error - {e}")


def main():
    """Main function that starts the master and worker processes."""
    # Connect to Redis
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=False
    )
    # Flush Redis to clear any existing data
    redis_client.flushdb()

    store = distributed.RedisStore(redis_client)

    # Create and start master
    master = distributed.DistributedTqdmMaster(
        store=store,
        total_shards=TOTAL_SHARDS,
        shard_size=SHARD_SIZE,
        description="Distributed Task Progress",
        refresh_interval=REFRESH_INTERVAL,
        heal_timeout=HEAL_TIMEOUT
    )
    master.start()

    # Create and start worker processes
    workers = []
    for i in range(5):  # Start 5 workers
        worker_id = f"worker_{i}"
        p = Process(target=worker_process, args=(worker_id,))
        workers.append(p)
        p.start()
        # Add some delay between starting workers
        time.sleep(0.5)

    # Wait for all workers to complete
    for p in workers:
        p.join()

    # Stop master
    master.stop()

    # Print final monitoring data
    monitoring_data = master.get_monitoring_data()
    print(f"\nFinal Monitoring Data:")
    print(f"Total Tasks: {monitoring_data['total_tasks']}")
    print(f"Completed Tasks: {monitoring_data['completed_tasks']}")
    print(f"Active Shards: {monitoring_data['active_shards']}")
    print(f"Failed Shards: {monitoring_data['failed_shards']}")
    print(f"Total Shards: {monitoring_data['total_shards']}")


if __name__ == "__main__":
    main()
