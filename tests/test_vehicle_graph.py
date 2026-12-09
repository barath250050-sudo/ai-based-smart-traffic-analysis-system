import unittest

from backend.vehicle_graph import tree_graph_edges


class TreeGraphEdgesTests(unittest.TestCase):
    def test_connects_all_vehicles_with_shortest_tree_edges(self):
        self.assertEqual(
            tree_graph_edges(
                {
                    1: (0, 0),
                    2: (2, 0),
                    3: (3, 1),
                    4: (10, 0),
                }
            ),
            [(2, 3), (1, 2), (3, 4)],
        )

    def test_no_edges_for_fewer_than_two_vehicles(self):
        self.assertEqual(tree_graph_edges({}), [])
        self.assertEqual(tree_graph_edges({1: (10, 10)}), [])


if __name__ == "__main__":
    unittest.main()
