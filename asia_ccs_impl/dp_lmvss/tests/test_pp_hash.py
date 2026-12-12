"""Fixed vectors shared with cpp_dp_lmvss/test_pp_hash.cpp."""
from dataclasses import replace
import unittest

from asia_ccs_impl.dp_lmvss.params import DPLMVSSParams
from asia_ccs_impl.dp_lmvss.protocol import _compute_pp_hash, setup


class TestParameterDigest(unittest.TestCase):
    def test_pp_v2(self):
        sid = bytes([0xAA]) * 32
        p = DPLMVSSParams(n=5, t=3, u=192)
        base = setup(p, sid)
        self.assertEqual(base.pp_hash.hex(), "fddcb9b1a9638b40d93aa27f1fc737d0088dbcda0f65d1ea7ac5dac4f2654847")
        narrow = setup(replace(p, delta=0.5), sid)
        self.assertEqual(narrow.pp_hash.hex(), "920eb68f6247b4394e790a37457b06de06b00be6926b1ebced37f8296c5b9c2b")
        self.assertNotEqual(base.A_kem_ntt, narrow.A_kem_ntt)
        self.assertNotEqual(base.A1_rem_ntt, narrow.A1_rem_ntt)
        self.assertNotEqual(narrow.pp_hash, _compute_pp_hash(replace(p, delta=0.5000001), sid))
        self.assertNotEqual(base.pp_hash, _compute_pp_hash(p, sid + b"x"))
        self.assertNotEqual(_compute_pp_hash(replace(p, seed_bytes=64), sid * 2),
                            _compute_pp_hash(p, sid * 2))
        for key, value in dict(
            alpha_rej=12, dual_checks=4, q_kem=7681,
            d_kem=4, eta_kem=3, crt_moduli=p.crt_moduli[::-1],
        ).items():
            with self.subTest(field=key):
                self.assertNotEqual(base.pp_hash, _compute_pp_hash(replace(p, **{key: value}), sid))
