import unittest
from dataclasses import replace

from asia_ccs_impl.dp_lmvss.params import DPLMVSSParams
from asia_ccs_impl.dp_lmvss.protocol import (
    keygen, pseudo_share_gen, reconstruct, setup, stage_deal, verify_deal,
)
from asia_ccs_impl.dp_lmvss.ring import lagrange_weights_at_zero


class TestReconstruction(unittest.TestCase):
    def test_checked_weights_and_ids(self):
        params = DPLMVSSParams(n=3, t=2, u=3)
        pp = setup(params, bytes([1]) * 32)
        keys = [keygen(pp, j, bytes([j]) * 32) for j in range(1, 4)]
        secret = [0.75, -0.25, 0.5]
        d = stage_deal(pp, [kp.pk_ntt for kp in keys], 1, secret, bytes([4]) * 32)
        self.assertTrue(verify_deal(pp, d))
        a, b = [pseudo_share_gen(pp, kp, d) for kp in keys[:2]]
        w = lagrange_weights_at_zero([1, 2], params.p)
        reverse = lagrange_weights_at_zero([2, 1], params.p)
        other = lagrange_weights_at_zero([1, 2], 3329)
        with self.assertRaises(ValueError):
            lagrange_weights_at_zero([1, 1], params.p)
        for verify in (True, False):
            self.assertEqual(reconstruct(pp, d, [a, b], verify, w), secret)
            for shares, hint in [
                ([a, a], None), ([a, a], w), ([a, b], [0, 0]),
                ([a, b], [1]), ([a, b], other), ([b, a], w),
                ([replace(a, participant_id=0), b], None),
                ([replace(a, participant_id=4), b], None),
            ]:
                with self.assertRaises(ValueError):
                    reconstruct(pp, d, shares, verify, hint)
            self.assertEqual(reconstruct(pp, d, [b, a], verify, reverse), secret)
