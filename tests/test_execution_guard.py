"""Behavioral regression checks for the opt-in command execution scope."""
import unittest
from src.agents.execution import execution_guard as module

class GuardTests(unittest.TestCase):
    def test_guard(self):
        with self.subTest("direct action denied"):
            with self.assertRaises(PermissionError):
                module.require_authorized_action('move_to')
        with self.subTest("authorization scoped by registered operation"):
            with module.authorized_action('execution.action.move_to', 'command-1'):
                module.require_authorized_action('move_to')
                with self.assertRaises(PermissionError):
                    module.require_authorized_action('pick_object')
            with self.assertRaises(PermissionError):
                module.require_authorized_action('move_to')
        with self.subTest("scope restored on failure"):
            with self.assertRaises(ValueError):
                with module.authorized_action('execution.action.move_to', 'one'):
                    raise ValueError('failure')
            with self.assertRaises(PermissionError):
                module.require_authorized_action('move_to')
        with self.subTest("invalid scope is denied"):
            for op, cmd in (('', 'x'), ('x','')):
                with self.assertRaises(PermissionError):
                    with module.authorized_action(op, cmd):
                        pass

    def test_nested_scope_is_denied_and_outer_scope_is_preserved(self):
        with module.authorized_action('execution.action.move_to', 'one'):
            # The guard explicitly prohibits nested dispatch scopes. Verify
            # rejection and that it cannot replace the original authority.
            with self.assertRaises(PermissionError):
                with module.authorized_action('execution.action.pick_object', 'two'):
                    self.fail('nested scope must not be entered')
            module.require_authorized_action('move_to')
            with self.assertRaises(PermissionError):
                module.require_authorized_action('pick_object')
        with self.assertRaises(PermissionError):
            module.require_authorized_action('move_to')

    def test_robot_adapter_blocks_direct_commands_and_reads(self):
        class Raw:
            calls = 0
            def stop(self):
                self.calls += 1
                return True
            def get_pose(self):
                return (0, 0, 0)
        raw = Raw()
        proxy = module.GuardedRobotAdapter(raw)
        self.assertTrue(proxy.supports_capability('stop'))
        with self.assertRaises(PermissionError):
            proxy.stop()
        with self.assertRaises(PermissionError):
            proxy.get_pose()
        self.assertEqual(raw.calls, 0)
        with module.authorized_action('execution.action.stop', 'one'):
            self.assertTrue(proxy.stop())
        self.assertEqual(raw.calls, 1)

    def test_robot_adapter_does_not_expose_private_attributes(self):
        class Raw:
            def stop(self):
                return True
        proxy = module.GuardedRobotAdapter(Raw())
        with self.assertRaises(AttributeError):
            proxy._hidden


if __name__ == '__main__':
    unittest.main()