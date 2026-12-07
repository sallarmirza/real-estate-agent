import unittest
from unittest.mock import Mock, patch

from memory import long_term_memory, short_term_memory


class PoolShutdownTests(unittest.TestCase):
    def test_checkpointer_pool_closes_and_clears_global_references(self):
        pool = Mock()
        checkpointer = Mock()

        with (
            patch.object(short_term_memory, "_pool", pool),
            patch.object(short_term_memory, "_checkpointer", checkpointer),
        ):
            short_term_memory.close_checkpointer()

            pool.close.assert_called_once_with()
            self.assertIsNone(short_term_memory._pool)
            self.assertIsNone(short_term_memory._checkpointer)

    def test_crm_pool_closes_and_clears_global_reference(self):
        pool = Mock()

        with patch.object(long_term_memory, "_pool", pool):
            long_term_memory.close_pool()

            pool.close.assert_called_once_with()
            self.assertIsNone(long_term_memory._pool)


if __name__ == "__main__":
    unittest.main()
