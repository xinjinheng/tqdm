"""
Tests for distributed tqdm module.
"""
import time
import unittest
from unittest.mock import Mock, patch
import redis
from tqdm import distributed
from tqdm.distributed import ShardStatus, ShardMetadata, ShardState, RedisStore


class TestShardStatus(unittest.TestCase):
    """Test ShardStatus enum."""

    def test_enum_values(self):
        """Test that enum values are correct."""
        self.assertEqual(ShardStatus.PENDING.value, "pending")
        self.assertEqual(ShardStatus.IN_PROGRESS.value, "in_progress")
        self.assertEqual(ShardStatus.COMPLETED.value, "completed")
        self.assertEqual(ShardStatus.FAILED.value, "failed")
        self.assertEqual(ShardStatus.SUSPENDED.value, "suspended")


class TestShardMetadata(unittest.TestCase):
    """Test ShardMetadata dataclass."""

    def test_initialization(self):
        """Test that ShardMetadata is initialized correctly."""
        shard_id = "test_shard"
        total_tasks = 100
        description = "Test Shard"

        metadata = ShardMetadata(
            shard_id=shard_id,
            total_tasks=total_tasks,
            description=description
        )

        self.assertEqual(metadata.shard_id, shard_id)
        self.assertEqual(metadata.total_tasks, total_tasks)
        self.assertEqual(metadata.description, description)
        self.assertIsInstance(metadata.created_at, float)
        self.assertIsInstance(metadata.updated_at, float)


class TestShardState(unittest.TestCase):
    """Test ShardState dataclass."""

    def test_initialization(self):
        """Test that ShardState is initialized correctly."""
        status = ShardStatus.IN_PROGRESS
        completed_tasks = 50
        worker_id = "test_worker"
        lease_expiry = time.time() + 30.0
        error_message = None

        state = ShardState(
            status=status,
            completed_tasks=completed_tasks,
            worker_id=worker_id,
            lease_expiry=lease_expiry,
            error_message=error_message
        )

        self.assertEqual(state.status, status)
        self.assertEqual(state.completed_tasks, completed_tasks)
        self.assertEqual(state.worker_id, worker_id)
        self.assertEqual(state.lease_expiry, lease_expiry)
        self.assertEqual(state.error_message, error_message)
        self.assertIsInstance(state.last_updated, float)


class TestRedisStore(unittest.TestCase):
    """Test RedisStore class."""

    def setUp(self):
        """Set up test fixtures."""
        # Connect to Redis
        self.redis_client = redis.Redis(
            host='localhost',
            port=6379,
            db=1,
            decode_responses=False
        )
        # Flush Redis to clear any existing data
        self.redis_client.flushdb()
        # Create RedisStore instance
        self.store = RedisStore(self.redis_client, prefix="test_tqdm_dist:")

    def tearDown(self):
        """Tear down test fixtures."""
        # Flush Redis
        self.redis_client.flushdb()

    def test_shard_metadata(self):
        """Test setting and getting shard metadata."""
        shard_id = "test_shard"
        metadata = ShardMetadata(
            shard_id=shard_id,
            total_tasks=100,
            description="Test Shard"
        )

        # Set metadata
        result = self.store.set_shard_metadata(shard_id, metadata)
        self.assertTrue(result)

        # Get metadata
        retrieved_metadata = self.store.get_shard_metadata(shard_id)
        self.assertIsNotNone(retrieved_metadata)
        self.assertEqual(retrieved_metadata.shard_id, shard_id)
        self.assertEqual(retrieved_metadata.total_tasks, 100)
        self.assertEqual(retrieved_metadata.description, "Test Shard")

    def test_shard_state(self):
        """Test setting and getting shard state."""
        shard_id = "test_shard"
        state = ShardState(
            status=ShardStatus.IN_PROGRESS,
            completed_tasks=50,
            worker_id="test_worker",
            lease_expiry=time.time() + 30.0
        )

        # Set state
        result = self.store.set_shard_state(shard_id, state)
        self.assertTrue(result)

        # Get state
        retrieved_state = self.store.get_shard_state(shard_id)
        self.assertIsNotNone(retrieved_state)
        self.assertEqual(retrieved_state.status, ShardStatus.IN_PROGRESS)
        self.assertEqual(retrieved_state.completed_tasks, 50)
        self.assertEqual(retrieved_state.worker_id, "test_worker")
        self.assertAlmostEqual(retrieved_state.lease_expiry, state.lease_expiry, delta=0.1)

    def test_lease_management(self):
        """Test lease acquisition, renewal, and release."""
        shard_id = "test_shard"
        worker_id = "test_worker"
        lease_duration = 30.0

        # Acquire lease
        result = self.store.acquire_lease(shard_id, worker_id, lease_duration)
        self.assertTrue(result)

        # Try to acquire lease with another worker
        result = self.store.acquire_lease(shard_id, "another_worker", lease_duration)
        self.assertFalse(result)

        # Renew lease
        result = self.store.renew_lease(shard_id, worker_id, lease_duration)
        self.assertTrue(result)

        # Release lease
        result = self.store.release_lease(shard_id, worker_id)
        self.assertTrue(result)

        # Try to acquire lease again with another worker
        result = self.store.acquire_lease(shard_id, "another_worker", lease_duration)
        self.assertTrue(result)

    def test_expired_lease(self):
        """Test that expired leases can be acquired by other workers."""
        shard_id = "test_shard"
        worker_id = "test_worker"
        lease_duration = 0.1  # Short lease duration

        # Acquire lease
        result = self.store.acquire_lease(shard_id, worker_id, lease_duration)
        self.assertTrue(result)

        # Wait for lease to expire
        time.sleep(0.2)

        # Try to acquire lease with another worker
        result = self.store.acquire_lease(shard_id, "another_worker", lease_duration)
        self.assertTrue(result)


class TestDistributedTqdmMaster(unittest.TestCase):
    """Test DistributedTqdmMaster class."""

    def setUp(self):
        """Set up test fixtures."""
        # Create mock store
        self.store = Mock(spec=distributed.DistributedStore)
        # Mock get_all_shard_ids to return empty list
        self.store.get_all_shard_ids.return_value = []

    def test_initialization(self):
        """Test that DistributedTqdmMaster is initialized correctly."""
        total_shards = 10
        shard_size = 100

        master = distributed.DistributedTqdmMaster(
            store=self.store,
            total_shards=total_shards,
            shard_size=shard_size,
            description="Test Progress"
        )

        self.assertEqual(master.total_shards, total_shards)
        self.assertEqual(master.shard_size, shard_size)
        self.assertEqual(master.description, "Test Progress")
        self.assertEqual(master.total_tasks, total_shards * shard_size)

    @patch('tqdm.distributed.tqdm_std')
    def test_start_stop(self, mock_tqdm):
        """Test starting and stopping the master."""
        master = distributed.DistributedTqdmMaster(
            store=self.store,
            total_shards=10,
            shard_size=100
        )

        # Start master
        master.start()
        self.assertTrue(master._running)
        self.assertIsNotNone(master._thread)
        self.assertIsNotNone(master._tqdm)
        mock_tqdm.assert_called_once()

        # Stop master
        master.stop()
        self.assertFalse(master._running)
        self.assertIsNone(master._tqdm)


class TestDistributedTqdmWorker(unittest.TestCase):
    """Test DistributedTqdmWorker class."""

    def setUp(self):
        """Set up test fixtures."""
        # Create mock store
        self.store = Mock(spec=distributed.DistributedStore)
        self.worker_id = "test_worker"

    def test_initialization(self):
        """Test that DistributedTqdmWorker is initialized correctly."""
        worker = distributed.DistributedTqdmWorker(
            store=self.store,
            worker_id=self.worker_id,
            lease_duration=30.0,
            lease_renew_interval=10.0
        )

        self.assertEqual(worker.store, self.store)
        self.assertEqual(worker.worker_id, self.worker_id)
        self.assertEqual(worker.lease_duration, 30.0)
        self.assertEqual(worker.lease_renew_interval, 10.0)

    def test_acquire_shard(self):
        """Test acquiring a shard."""
        # Mock store methods
        self.store.get_all_shard_ids.return_value = ["test_shard"]
        self.store.get_shard_state.return_value = ShardState(status=ShardStatus.PENDING)
        self.store.acquire_lease.return_value = True

        worker = distributed.DistributedTqdmWorker(
            store=self.store,
            worker_id=self.worker_id
        )

        # Acquire shard
        shard_id = worker.acquire_shard()
        self.assertEqual(shard_id, "test_shard")
        self.assertEqual(worker._current_shard_id, "test_shard")
        self.assertTrue(worker._running)
        self.assertIsNotNone(worker._renew_thread)

        # Verify store methods were called
        self.store.get_all_shard_ids.assert_called_once()
        self.store.get_shard_state.assert_called_once_with("test_shard")
        self.store.acquire_lease.assert_called_once_with(
            "test_shard", self.worker_id, worker.lease_duration
        )

    def test_update_progress(self):
        """Test updating shard progress."""
        # Mock store methods
        self.store.get_shard_state.return_value = ShardState(
            status=ShardStatus.IN_PROGRESS,
            completed_tasks=0,
            worker_id=self.worker_id
        )

        worker = distributed.DistributedTqdmWorker(
            store=self.store,
            worker_id=self.worker_id
        )
        # Set current shard
        worker._current_shard_id = "test_shard"

        # Update progress
        worker.update_shard_progress(50)

        # Verify store methods were called
        self.store.get_shard_state.assert_called_once_with("test_shard")
        self.store.set_shard_state.assert_called_once()
        # Check that the state was updated correctly
        args, kwargs = self.store.set_shard_state.call_args
        self.assertEqual(args[0], "test_shard")
        self.assertEqual(args[1].completed_tasks, 50)

    def test_complete_shard(self):
        """Test completing a shard."""
        # Mock store methods
        self.store.get_shard_state.return_value = ShardState(
            status=ShardStatus.IN_PROGRESS,
            completed_tasks=100,
            worker_id=self.worker_id
        )

        worker = distributed.DistributedTqdmWorker(
            store=self.store,
            worker_id=self.worker_id
        )
        # Set current shard and running flag
        worker._current_shard_id = "test_shard"
        worker._running = True
        # Mock renew thread
        worker._renew_thread = Mock()
        worker._renew_thread.join = Mock()

        # Complete shard
        worker.complete_shard()

        # Verify store methods were called
        self.store.get_shard_state.assert_called_once_with("test_shard")
        self.store.set_shard_state.assert_called_once()
        self.store.release_lease.assert_called_once_with("test_shard", self.worker_id)
        # Check that the state was updated correctly
        args, kwargs = self.store.set_shard_state.call_args
        self.assertEqual(args[0], "test_shard")
        self.assertEqual(args[1].status, ShardStatus.COMPLETED)
        # Check that the thread was joined
        worker._renew_thread.join.assert_called_once()
        # Check that current shard is None
        self.assertIsNone(worker._current_shard_id)
        self.assertFalse(worker._running)


if __name__ == '__main__':
    unittest.main()
