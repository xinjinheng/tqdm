"""Example demonstrating the use of DistributedTqdm for distributed task processing."""
import time
import threading
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from tqdm import DistributedTqdm, trange_distributed


# Example 1: Basic distributed task processing with threads
def basic_thread_example():
    """Basic example using threads for distributed processing."""
    print("=== Basic Thread Example ===")
    
    # Total number of tasks to process
    total_tasks = 1000
    
    # Number of worker threads
    num_workers = 5
    
    # Results storage
    results = []
    
    def worker_task(worker_id):
        """Task performed by each worker."""
        # Create a DistributedTqdm instance for this worker
        with DistributedTqdm(
            total=total_tasks,
            shard_size=100,
            worker_id=f"thread_worker_{worker_id}",
            update_interval=0.5,
            redis_url="redis://localhost:6379/0"
        ) as dtqdm:
            # Iterate over tasks assigned to this worker
            for task_id in dtqdm:
                # Simulate some work
                time.sleep(0.001)
                # Store result
                results.append(f"Task {task_id} processed by worker {worker_id}")
    
    # Create and start worker threads
    threads = []
    for i in range(num_workers):
        thread = threading.Thread(target=worker_task, args=(i,))
        thread.start()
        threads.append(thread)
    
    # Wait for all threads to finish
    for thread in threads:
        thread.join()
    
    print(f"Total tasks processed: {len(results)}")
    print(f"Expected tasks: {total_tasks}")
    print("\n")


# Example 2: Using trange_distributed for range-based tasks
def trange_example():
    """Example using trange_distributed for range-based tasks."""
    print("=== trange_distributed Example ===")
    
    # Total number of iterations
    total = 500
    
    # Number of workers
    num_workers = 3
    
    def worker_task(worker_id):
        """Task performed by each worker."""
        # Use trange_distributed to iterate over a range
        for i in trange_distributed(
            total,
            shard_size=50,
            worker_id=f"trange_worker_{worker_id}",
            desc=f"Worker {worker_id}"
        ):
            # Simulate work
            time.sleep(0.002)
    
    # Use ThreadPoolExecutor for concurrency
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        executor.map(worker_task, range(num_workers))
    
    print("\n")


# Example 3: Process-based parallelism with DistributedTqdm
def process_example():
    """Example using multiprocessing for distributed processing."""
    print("=== Multiprocessing Example ===")
    
    # Total tasks
    total_tasks = 800
    
    # Number of processes
    num_processes = 4
    
    def worker_task(worker_id):
        """Task performed by each process."""
        with DistributedTqdm(
            total=total_tasks,
            shard_size=80,
            worker_id=f"process_worker_{worker_id}",
            update_interval=1.0
        ) as dtqdm:
            for task_id in dtqdm:
                # Simulate CPU-bound work
                result = 0
                for j in range(1000):
                    result += j
                time.sleep(0.001)
    
    # Create and start processes
    processes = []
    for i in range(num_processes):
        process = multiprocessing.Process(target=worker_task, args=(i,))
        process.start()
        processes.append(process)
    
    # Wait for all processes to finish
    for process in processes:
        process.join()
    
    print("\n")


# Example 4: Handling node failures and recovery
def failure_recovery_example():
    """Example demonstrating failure recovery."""
    print("=== Failure Recovery Example ===")
    
    total_tasks = 200
    
    def worker_task(worker_id, should_fail=False):
        """Task that may fail."""
        try:
            with DistributedTqdm(
                total=total_tasks,
                shard_size=40,
                worker_id=f"failing_worker_{worker_id}"
            ) as dtqdm:
                for i, task_id in enumerate(dtqdm):
                    # Simulate work
                    time.sleep(0.005)
                    # Simulate failure after some tasks
                    if should_fail and i == 10:
                        print(f"Worker {worker_id} failing intentionally...")
                        raise Exception("Worker failure")
        except Exception as e:
            print(f"Worker {worker_id} failed: {e}")
    
    # Start a worker that will fail
    fail_thread = threading.Thread(target=worker_task, args=(0, True))
    fail_thread.start()
    fail_thread.join()
    
    # Wait a bit for the lease to expire
    print("Waiting for lease to expire...")
    time.sleep(5)
    
    # Start replacement workers
    print("Starting replacement workers...")
    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.map(worker_task, [1, 2])
    
    print("\n")


# Example 5: Monitoring progress from a separate process
def monitoring_example():
    """Example demonstrating progress monitoring."""
    print("=== Monitoring Example ===")
    
    total_tasks = 1000
    
    def worker_task(worker_id):
        """Worker task."""
        with DistributedTqdm(
            total=total_tasks,
            shard_size=100,
            worker_id=f"monitor_worker_{worker_id}"
        ) as dtqdm:
            for task_id in dtqdm:
                time.sleep(0.001)
    
    def monitor_task():
        """Monitor progress."""
        import redis
        import msgpack
        import zlib
        
        redis_client = redis.Redis(host='localhost', port=6379, db=0)
        
        print("\nMonitoring progress...")
        for _ in range(10):
            # Get all shards
            shard_keys = redis_client.keys("shard_*")
            total_progress = 0.0
            completed_shards = 0
            
            for key in shard_keys:
                try:
                    compressed_data = redis_client.get(key)
                    if compressed_data:
                        data = msgpack.unpackb(zlib.decompress(compressed_data))
                        total_progress += data.get("progress", 0.0)
                        if data.get("status") == "completed":
                            completed_shards += 1
                except Exception:
                    pass
            
            overall_progress = total_progress / len(shard_keys) if shard_keys else 0.0
            print(f"Progress: {overall_progress:.1%} | Completed shards: {completed_shards}/{len(shard_keys)}")
            time.sleep(1)
    
    # Start workers and monitor
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Start monitor
        executor.submit(monitor_task)
        # Start workers
        executor.map(worker_task, [0, 1, 2])
    
    print("\n")


if __name__ == "__main__":
    # Note: Before running these examples, make sure Redis is running on localhost:6379
    print("Note: Make sure Redis is running on localhost:6379 before executing these examples.")
    print("You can start Redis with: redis-server")
    print("\n")
    
    # Run examples
    try:
        basic_thread_example()
        trange_example()
        process_example()
        failure_recovery_example()
        monitoring_example()
        print("All examples completed successfully!")
    except Exception as e:
        print(f"An error occurred: {e}")
        print("Please ensure Redis is running and try again.")