from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
from socket_retry import DeferredRetries


class RetryFreshness(unittest.TestCase):
    def test_late_arrival_from_before_failure_cannot_authorize_retry(self):
        retries=DeferredRetries();retries.defer('d_flat_socket',100.)
        self.assertEqual(retries.release({'d_flat_socket':99.}, {'d_flat_socket'},set()),[])
        self.assertIn('d_flat_socket',retries.blocked)

    def test_new_observation_and_existing_estimate_are_both_required(self):
        retries=DeferredRetries()
        for n in ('seen','missing','placed'):retries.defer(n,100.)
        ready=retries.release(dict.fromkeys(('seen','missing','placed'),101.),{'seen','placed'},{'placed'})
        self.assertEqual(ready,['seen'])
        self.assertEqual(retries.blocked,{'missing','placed'})


if __name__=='__main__':unittest.main()
