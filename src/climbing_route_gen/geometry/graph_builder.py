"""Hold graph construction: vertices = holds, edges = physically possible hand moves.

This is deliberately the simplest possible version (edge <=> within a flat
max-reach radius in mm) so the rest of the pipeline (route search in
generation/) has something to run against. The real per-climber,
per-direction reach envelope (height + ape index, see the proposal's
biomechanical reach model) belongs in generation/reach_model.py and should
replace the flat `max_reach_mm` cutoff used here once it exists - this module
only needs *a* distance between two holds, not the final feasibility rule.
"""

from __future__ import annotations

import math

import networkx as nx

from climbing_route_gen.geometry.types import Hold

DEFAULT_MAX_REACH_MM = 1200.0  # generous placeholder; a real climber's reach is ~1.0-1.3m


def euclidean_mm(a: Hold, b: Hold) -> float:
    (ax, ay), (bx, by) = a.position_mm, b.position_mm
    return math.hypot(ax - bx, ay - by)


def build_hold_graph(holds: list[Hold], max_reach_mm: float = DEFAULT_MAX_REACH_MM) -> nx.Graph:
    """Build an undirected graph: an edge exists if two holds are within reach.

    Node attributes mirror the Hold fields (class_name, confidence, position_px,
    position_mm) so the graph alone is enough to draw/search without needing
    the original Hold list around. Edge weight is the real-world distance in mm.
    """
    graph = nx.Graph()

    for hold in holds:
        graph.add_node(
            hold.hold_id,
            class_name=hold.class_name,
            confidence=hold.confidence,
            position_px=hold.position_px,
            position_mm=hold.position_mm,
        )

    for i, hold_a in enumerate(holds):
        for hold_b in holds[i + 1 :]:
            distance = euclidean_mm(hold_a, hold_b)
            if distance <= max_reach_mm:
                graph.add_edge(hold_a.hold_id, hold_b.hold_id, distance_mm=distance)

    return graph


def nearest_holds(graph: nx.Graph, hold_id: int, k: int = 5) -> list[tuple[int, float]]:
    """The k closest holds (by edge weight) to a given hold - handy for sanity checks."""
    neighbors = [(other, data["distance_mm"]) for other, data in graph[hold_id].items()]
    return sorted(neighbors, key=lambda pair: pair[1])[:k]
