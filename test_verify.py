import unittest

import verify


class TestGoodVertexRegularity(unittest.TestCase):
    def test_spectrum_family_t4_t5_t6(self):
        for t in [4, 5, 6]:
            for s in range(2, t // 2 + 2):
                n, edges = verify.build_G_ts(t, s)
                self.assertEqual(len(verify.bad_vertices(n, edges)), t)
                self.assertEqual(verify.exact_edge_ideal_reg(n, edges), s)

    def test_reduction_on_edge_cases(self):
        # C_5 has 5 bad vertices and reg = 3
        c5 = {(i, (i + 1) % 5) for i in range(5)}
        self.assertEqual(len(verify.bad_vertices(5, c5)), 5)
        self.assertEqual(verify.exact_edge_ideal_reg(5, c5), 3)
        # C_4 has 0 bad vertices and reg = 2
        c4 = {(i, (i + 1) % 4) for i in range(4)}
        self.assertEqual(len(verify.bad_vertices(4, c4)), 0)
        self.assertEqual(verify.exact_edge_ideal_reg(4, c4), 2)

    def test_higher_degree_obstruction(self):
        for d in [3, 4, 5]:
            ngens, all_good, nfacets = verify.verify_higher_degree_ideal(d)
            self.assertTrue(all_good)
            self.assertEqual(nfacets, 2**d)
            self.assertGreater(ngens, 0)


if __name__ == "__main__":
    unittest.main()
