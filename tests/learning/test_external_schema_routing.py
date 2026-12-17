"""The JSON adapter must forward and compare the caller's semantic schema identity."""
import unittest

from src.agents.learning.external_dispatch import dispatch


class ExternalSchemaRouting(unittest.TestCase):
    def test_schema_is_forwarded_and_a_changed_schema_cannot_reuse_a_service(self):
        services = {}
        payload = {'op': 'configure', 'name': 'schema-test', 'feature_dim': 3, 'action_dim': 2,
                   'schema_fingerprint': 'rules-and-features-v1'}
        self.assertEqual(dispatch(services, payload)['status'], 'ok')
        self.assertEqual(services['schema-test'].config.schema_fingerprint, payload['schema_fingerprint'])
        self.assertFalse(dispatch(services, payload)['created'])
        rejected = dispatch(services, {**payload, 'schema_fingerprint': 'rules-and-features-v2'})
        self.assertEqual((rejected['status'], rejected['code']), ('rejected', 'learner_exists'))
