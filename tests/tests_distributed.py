"""Tests for distributed tqdm implementation."""
import time
import threading
import pytest
from unittest.mock import Mock, patch

from tqdm.distributed import DistributedTqdm, TaskShard, ShardStatus, DistributedMonitor


class TestTaskShard:
    """Test TaskShard dataclass."""
    def test_initialization(self):
        """Test TaskShard initialization."""
        shard = TaskShard(shard_id="test_shard", start_index=0, end_index=100)
        assert shard.shard_id == "test_shard"
        assert shard.start_index == 0
        assert shard.end_index == 100
        assert shard.status == ShardStatus.PENDING
        assert shard.worker_id is None
        assert shard.progress == 0.0
        assert shard.last_updated == 0.0
        assert shard.lease_expiry == 0.0

    def test_status_enum(self):
        """Test ShardStatus enum."""
        assert ShardStatus.PENDING.value == "pending"
        assert ShardStatus.PROCESSING.value == "processing"
        assert ShardStatus.COMPLETED.value == "completed"
        assert ShardStatus.FAILED.value == "failed"
        assert ShardStatus.SUSPENDED.value == "suspended"


class TestDistributedMonitor:
    """Test DistributedMonitor class."""
    @patch('redis.Redis')
    def test_initialization(self, mock_redis):
        """Test DistributedMonitor initialization."""
        monitor = DistributedMonitor(mock_redis, update_interval=0.5)
        assert monitor.redis_client == mock_redis
        assert monitor.update_interval == 0.5
        assert not monitor._stop_event.is_set()
        assert monitor._callbacks == []

    @patch('redis.Redis')
    def test_add_remove_callback(self, mock_redis):
        """Test adding and removing callbacks."""
        monitor = DistributedMonitor(mock_redis)
        callback = Mock()
        
        monitor.add_callback(callback)
        assert callback in monitor._callbacks
        
        monitor.remove_callback(callback)
        assert callback not in monitor._callbacks

    @patch('redis.Redis')
    def test_stop(self, mock_redis):
        """Test stopping the monitor."""
        monitor = DistributedMonitor(mock_redis)
        monitor.start()
        time.sleep(0.1)
        assert monitor.is_alive()
        
        monitor.stop()
        monitor.join()
        assert not monitor.is_alive()


class TestDistributedTqdm:
    """Test DistributedTqdm class."""
    @patch('redis.Redis')
    def test_initialization(self, mock_redis):
        """Test DistributedTqdm initialization."""
        mock_redis.keys.return_value = []
        mock_redis.get.return_value = None
        
        dtqdm = DistributedTqdm(total=1000, shard_size=100, redis_url="redis://localhost:6379/0")
        
        assert dtqdm.total == 1000
        assert dtqdm.shard_size == 100
        assert dtqdm.num_shards == 10
        assert len(dtqdm.shards) == 10
        assert dtqdm.redis_client == mock_redis
        assert dtqdm.worker_id.startswith("worker_")
        assert dtqdm.lease_duration == 30
        assert dtqdm.update_interval == 1.0
        
        # Check that shards were created and stored
        assert mock_redis.set.call_count == 10
        # Check that keys have the correct prefix
        for call in mock_redis.set.call_args_list:
            key = call[0][0]
            assert key.startswith("tqdm:shard_")
        
        dtqdm.close()

    @patch('redis.Redis')
    def test_acquire_shard(self, mock_redis):
        """Test acquiring a shard."""
        # Create a mock shard
        shard_data = {
            "shard_id": "shard_0",
            "start_index": 0,
            "end_index": 100,
            "status": ShardStatus.PENDING.value,
            "worker_id": None,
            "progress": 0.0,
            "last_updated": 0.0,
            "lease_expiry": 0.0
        }
        
        import msgpack
        import zlib
        mock_redis.keys.return_value = [b"tqdm:shard_0"]
        mock_redis.get.return_value = zlib.compress(msgpack.packb(shard_data))
        
        dtqdm = DistributedTqdm(total=100, shard_size=100)
        
        # Mock the pipeline
        mock_pipeline = Mock()
        mock_pipeline.watch.return_value = None
        mock_pipeline.multi.return_value = None
        mock_pipeline.execute.return_value = None
        mock_redis.pipeline.return_value = mock_pipeline
        
        # Acquire the shard
        shard = dtqdm._acquire_shard()
        
        assert shard is not None
        assert shard.shard_id == "shard_0"
        assert shard.status == ShardStatus.PROCESSING
        assert shard.worker_id == dtqdm.worker_id
        assert shard.lease_expiry > 0
        
        # Check that the pipeline watched the correct key
        mock_pipeline.watch.assert_called_once_with("tqdm:shard_0")
        
        dtqdm.close()

    @patch('redis.Redis')
    def test_update_progress(self, mock_redis):
        """Test updating progress."""
        # Create a mock shard
        shard_data = {
            "shard_id": "shard_0",
            "start_index": 0,
            "end_index": 100,
            "status": ShardStatus.PROCESSING.value,
            "worker_id": "test_worker",
            "progress": 0.0,
            "last_updated": 0.0,
            "lease_expiry": time.time() + 30
        }
        
        import msgpack
        import zlib
        mock_redis.keys.return_value = [b"tqdm:shard_0"]
        mock_redis.get.return_value = zlib.compress(msgpack.packb(shard_data))
        
        dtqdm = DistributedTqdm(total=100, shard_size=100, worker_id="test_worker")
        dtqdm._current_shard = dtqdm._get_shard("shard_0")
        
        # Update progress
        dtqdm.update(10)
        assert dtqdm._current_shard.progress == 0.1
        assert dtqdm._current_shard.last_updated > 0
        assert mock_redis.set.call_count > 0
        
        # Update to completion
        dtqdm.update(90)
        assert dtqdm._current_shard.progress == 1.0
        assert dtqdm._current_shard.status == ShardStatus.COMPLETED
        assert dtqdm._current_shard is None
        
        dtqdm.close()

    @patch('redis.Redis')
    def test_iteration(self, mock_redis):
        """Test iteration over tasks."""
        # Create mock shards
        shard_data_0 = {
            "shard_id": "shard_0",
            "start_index": 0,
            "end_index": 10,
            "status": ShardStatus.PENDING.value,
            "worker_id": None,
            "progress": 0.0,
            "last_updated": 0.0,
            "lease_expiry": 0.0
        }
        
        shard_data_1 = {
            "shard_id": "shard_1",
            "start_index": 10,
            "end_index": 20,
            "status": ShardStatus.PENDING.value,
            "worker_id": None,
            "progress": 0.0,
            "last_updated": 0.0,
            "lease_expiry": 0.0
        }
        
        import msgpack
        import zlib
        mock_redis.keys.side_effect = [
            [b"tqdm:shard_0", b"tqdm:shard_1"],
            [b"tqdm:shard_0", b"tqdm:shard_1"],
            [b"tqdm:shard_0", b"tqdm:shard_1"]
        ]
        
        def mock_get(key):
            if key == b"tqdm:shard_0":
                return zlib.compress(msgpack.packb(shard_data_0))
            elif key == b"tqdm:shard_1":
                return zlib.compress(msgpack.packb(shard_data_1))
            return None
        
        mock_redis.get.side_effect = mock_get
        
        # Mock pipeline for shard acquisition
        mock_pipeline = Mock()
        mock_pipeline.watch.return_value = None
        mock_pipeline.multi.return_value = None
        mock_pipeline.execute.return_value = None
        mock_redis.pipeline.return_value = mock_pipeline
        
        dtqdm = DistributedTqdm(total=20, shard_size=10)
        
        # Iterate over tasks
        task_count = 0
        for task in dtqdm:
            assert task >= 0 and task < 20
            task_count += 1
            time.sleep(0.01)  # Small delay to simulate work
        
        assert task_count == 20
        assert dtqdm.n == 20
        
        dtqdm.close()

    @patch('redis.Redis')
    def test_multiple_workers(self, mock_redis):
        """Test multiple workers processing tasks."""
        total_tasks = 100
        shard_size = 20
        num_workers = 3
        
        # Initialize DistributedTqdm instances for each worker
        workers = []
        for i in range(num_workers):
            worker = DistributedTqdm(
                total=total_tasks,
                shard_size=shard_size,
                worker_id=f"worker_{i}",
                update_interval=0.1
            )
            workers.append(worker)
        
        # Simulate workers processing tasks
        def worker_task(worker):
            for _ in worker:
                time.sleep(0.001)  # Simulate work
            worker.close()
        
        threads = []
        for worker in workers:
            thread = threading.Thread(target=worker_task, args=(worker,))
            thread.start()
            threads.append(thread)
        
        # Wait for all workers to finish
        for thread in threads:
            thread.join()
        
        # Check that all tasks were processed
        total_completed = sum(worker.n for worker in workers)
        assert total_completed == total_tasks


if __name__ == "__main__":
    pytest.main([__file__])