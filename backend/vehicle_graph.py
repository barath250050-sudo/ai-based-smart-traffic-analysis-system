from collections.abc import Mapping
from itertools import combinations


def tree_graph_edges(
    vehicle_centers: Mapping[int, tuple[int, int]],
) -> list[tuple[int, int]]:
    vehicle_ids = sorted(vehicle_centers)
    if len(vehicle_ids) < 2:
        return []

    parents = {vehicle_id: vehicle_id for vehicle_id in vehicle_ids}

    def find_root(vehicle_id: int) -> int:
        while parents[vehicle_id] != vehicle_id:
            parents[vehicle_id] = parents[parents[vehicle_id]]
            vehicle_id = parents[vehicle_id]
        return vehicle_id

    candidate_edges = []
    for vehicle_a, vehicle_b in combinations(vehicle_ids, 2):
        x1, y1 = vehicle_centers[vehicle_a]
        x2, y2 = vehicle_centers[vehicle_b]
        distance_squared = (x1 - x2) ** 2 + (y1 - y2) ** 2
        candidate_edges.append((distance_squared, vehicle_a, vehicle_b))
    candidate_edges.sort()

    tree_edges = []
    for _, vehicle_a, vehicle_b in candidate_edges:
        root_a = find_root(vehicle_a)
        root_b = find_root(vehicle_b)
        if root_a != root_b:
            parents[root_a] = root_b
            tree_edges.append((vehicle_a, vehicle_b))
            if len(tree_edges) == len(vehicle_ids) - 1:
                break

    return tree_edges
