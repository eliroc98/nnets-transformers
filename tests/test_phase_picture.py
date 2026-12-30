import unittest
import numpy as np
from nnets_transformer.phases import picture


class PictureTests(unittest.TestCase):
    def test_a_hub_of_several_roles_takes_the_first(self):
        hub = {"Sending": np.array([[1, 0, 0, 0]], bool), "In between": np.array([[1, 1, 0, 0]], bool), "Receiving": np.array([[1, 1, 1, 0]], bool)}
        self.assertEqual(picture.role(hub, 0).tolist(), ["Sending", "In between", "Receiving", "No hub"])

    names = ["hook_embed", *(f"blocks.{l}.{s}" for l in range(4) for s in ("attn.hook_q", "attn.hook_z", "mlp.hook_post"))]

    def links(self):
        W = np.zeros((13, 13))
        W[0, 1:], W[3, 4:], W[1, 2] = .5, .25, .8  # the embedding, MLP 0, and query 0 to head output 0
        return W

    def test_components_stand_in_the_order_of_the_model(self):
        x = picture.line(self.names)
        self.assertEqual(sorted(x), list(x))
        self.assertEqual(len(set(x)), 13)

    def test_arcs_join_their_components_above_the_line(self):
        x = picture.line(self.names)
        a, b = np.nonzero(self.links())
        paths = picture.arcs(x, a, b)
        np.testing.assert_allclose(paths[:, 0], np.stack([x[a], 0 * x[a]], -1), atol=1e-9)
        np.testing.assert_allclose(paths[:, -1], np.stack([x[b], 0 * x[b]], -1), atol=1e-9)
        self.assertGreaterEqual(paths[..., 1].min(), -1e-9)

    def test_river_counts_every_link_once_on_each_side(self):
        W = self.links()
        sent, received = picture.river(dict(names=self.names, W=np.stack([W, W / 2]), steps=[0, 1]))
        for table in (sent, received):
            np.testing.assert_allclose(table.sum(axis=1), [W.sum(), W.sum() / 2])
        self.assertEqual(sent.loc[0, ["Embedding", "MLP 0", "All others"]].tolist(), [6., 2.25, .8])

    def test_titles(self):
        self.assertEqual([picture.title(n) for n in ("hook_embed", "blocks.3.mlp.hook_post", "blocks.0.attn.hook_z")], ["Embedding", "MLP 3", "Head output 0"])


if __name__ == "__main__":
    unittest.main()
