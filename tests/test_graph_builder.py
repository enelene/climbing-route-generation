from climbing_route_gen.geometry.graph_builder import build_hold_graph, nearest_holds
from climbing_route_gen.geometry.types import Hold, load_holds, save_holds


def _hold(hold_id: int, x_mm: float, y_mm: float, class_name: str = "crimp") -> Hold:
    return Hold(
        hold_id=hold_id,
        class_name=class_name,
        confidence=0.9,
        position_px=(x_mm, y_mm),  # pixel position irrelevant to these tests
        position_mm=(x_mm, y_mm),
    )


def test_build_hold_graph_connects_nearby_holds():
    holds = [_hold(0, 0, 0), _hold(1, 500, 0), _hold(2, 5000, 0)]

    graph = build_hold_graph(holds, max_reach_mm=1200)

    assert graph.has_edge(0, 1)
    assert not graph.has_edge(0, 2)
    assert not graph.has_edge(1, 2)
    assert graph.nodes[0]["class_name"] == "crimp"


def test_build_hold_graph_edge_weight_is_euclidean_distance():
    holds = [_hold(0, 0, 0), _hold(1, 300, 400)]  # 3-4-5 triangle -> distance 500

    graph = build_hold_graph(holds, max_reach_mm=1200)

    assert graph.edges[0, 1]["distance_mm"] == 500.0


def test_nearest_holds_sorted_by_distance():
    holds = [_hold(0, 0, 0), _hold(1, 100, 0), _hold(2, 50, 0), _hold(3, 1000, 0)]

    graph = build_hold_graph(holds, max_reach_mm=1200)
    result = nearest_holds(graph, 0, k=2)

    assert [hold_id for hold_id, _dist in result] == [2, 1]


def test_save_and_load_holds_roundtrip(tmp_path):
    holds = [_hold(0, 0, 0), _hold(1, 123.4, 567.8, class_name="sloper")]
    path = tmp_path / "holds.json"

    save_holds(holds, path)
    loaded = load_holds(path)

    assert loaded == holds
