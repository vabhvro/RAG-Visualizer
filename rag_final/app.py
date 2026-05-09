from flask import Flask, render_template, request, session
from graph_logic import ResourceAllocationGraph
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

app = Flask(__name__)
app.secret_key = "rag-visualizer-secret-key"

rag = ResourceAllocationGraph()


def cycle_path_string(rag):
    """
    Return the cycle path string only when detect_deadlock() confirms a TRUE deadlock
    (i.e. 2+ processes in cycle). Returns "" for single-process cycles or no cycle.

    FIX: Previously this called get_cycle_nodes() directly and always showed the banner
    for ANY cycle, including the single-process P1->R1->P1 case. Now it gates on
    detect_deadlock() first, so single-process cycles are silently ignored.
    """
    # Gate: only show the cycle banner for real multi-process deadlocks
    if not rag.detect_deadlock():
        return ""
    nodes = rag.get_cycle_nodes()
    if not nodes:
        return ""
    return " → ".join(nodes + [nodes[0]])


def cycle_edge_set(nodes):
    if not nodes:
        return set()
    n = len(nodes)
    return {(nodes[i], nodes[(i + 1) % n]) for i in range(n)}


def render_home(error=None, success=None):
    graph_url = session.get("graph_url")
    return render_template(
        "index.html",
        processes=sorted(rag.processes),
        resources=sorted(rag.resources),
        graph_url=graph_url,
        cycle_path=cycle_path_string(rag),
        is_deadlock=rag.detect_deadlock(),
        error=error,
        success=success,
    )


@app.route("/", methods=["GET", "POST"])
def home():
    error = None
    success = None
    if request.method == "POST":
        action = request.form.get("action", "request")
        try:
            if action == "reset":
                rag.reset()
                session.pop("graph_url", None)
                success = "Graph has been reset."
            elif action == "delete_process":
                name = request.form.get("node", "").strip()
                rag.remove_process(name)
                success = f"Process '{name}' removed."
            elif action == "delete_resource":
                name = request.form.get("node", "").strip()
                rag.remove_resource(name)
                success = f"Resource '{name}' removed."
            elif action == "request":
                process = request.form.get("process", "").strip()
                resource = request.form.get("resource", "").strip()
                if not process or not resource:
                    error = "Both Process and Resource names are required."
                else:
                    rag.add_request(process, resource)
                    success = f"Request edge added: {process} → {resource}"
            elif action == "allocation":
                process = request.form.get("process", "").strip()
                resource = request.form.get("resource", "").strip()
                if not process or not resource:
                    error = "Both Process and Resource names are required."
                else:
                    rag.add_allocation(resource, process)
                    success = f"Allocation edge added: {resource} → {process}"
        except ValueError as e:
            error = str(e)
    return render_home(error=error, success=success)


def generate_graph():
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    os.makedirs(static_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    if rag.graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No nodes yet.\nAdd processes and resources above.",
                ha="center", va="center", color="#8b949e", fontsize=13,
                transform=ax.transAxes, family="monospace")
        ax.set_axis_off()
        plt.tight_layout()
        output_path = os.path.join(static_dir, "graph.png")
        plt.savefig(output_path, format="png", dpi=150, facecolor="#0d1117")
        plt.close(fig)
        return output_path

    pos = nx.spring_layout(rag.graph, seed=42, k=2.5)

    process_nodes = list(rag.processes)
    resource_nodes = list(rag.resources)

    # FIX: Only highlight cycle nodes red when detect_deadlock() confirms a true deadlock.
    # For single-process cycles, get_cycle_nodes() still returns nodes, but we must NOT
    # color them red — so we only use the cycle nodes when deadlock is confirmed.
    if rag.detect_deadlock():
        cycle_nodes = rag.get_cycle_nodes()
    else:
        cycle_nodes = []  # suppress red highlighting for non-deadlock cycles

    on_cycle_nodes = set(cycle_nodes)
    on_cycle = cycle_edge_set(cycle_nodes)

    if process_nodes:
        safe = [n for n in process_nodes if n not in on_cycle_nodes]
        dead = [n for n in process_nodes if n in on_cycle_nodes]
        if safe:
            nx.draw_networkx_nodes(rag.graph, pos, nodelist=safe, node_shape="o",
                                   node_color="#1f6feb", node_size=900, ax=ax)
        if dead:
            nx.draw_networkx_nodes(rag.graph, pos, nodelist=dead, node_shape="o",
                                   node_color="#f85149", node_size=950, ax=ax)

    if resource_nodes:
        safe = [n for n in resource_nodes if n not in on_cycle_nodes]
        dead = [n for n in resource_nodes if n in on_cycle_nodes]
        if safe:
            nx.draw_networkx_nodes(rag.graph, pos, nodelist=safe, node_shape="s",
                                   node_color="#3fb950", node_size=900, ax=ax)
        if dead:
            nx.draw_networkx_nodes(rag.graph, pos, nodelist=dead, node_shape="s",
                                   node_color="#f85149", node_size=950, ax=ax)

    request_edges = [(u, v) for u, v, d in rag.graph.edges(data=True) if d.get("kind") == "request"]
    allocation_edges = [(u, v) for u, v, d in rag.graph.edges(data=True) if d.get("kind") == "allocation"]
    req_normal = [e for e in request_edges if e not in on_cycle]
    req_wait = [e for e in request_edges if e in on_cycle]
    alloc_normal = [e for e in allocation_edges if e not in on_cycle]
    alloc_wait = [e for e in allocation_edges if e in on_cycle]

    ekw = dict(arrowstyle="-|>", arrowsize=20, width=2.0, connectionstyle="arc3,rad=0.07")
    if req_normal:
        nx.draw_networkx_edges(rag.graph, pos, edgelist=req_normal, edge_color="#8b949e", ax=ax, **ekw)
    if alloc_normal:
        nx.draw_networkx_edges(rag.graph, pos, edgelist=alloc_normal, edge_color="#3fb950", ax=ax, **ekw)
    if req_wait:
        nx.draw_networkx_edges(rag.graph, pos, edgelist=req_wait, edge_color="#f85149", ax=ax, **ekw)
    if alloc_wait:
        nx.draw_networkx_edges(rag.graph, pos, edgelist=alloc_wait, edge_color="#f85149", ax=ax, **ekw)

    nx.draw_networkx_labels(rag.graph, pos, font_size=10, font_color="white", font_weight="bold", ax=ax)

    ax.set_axis_off()
    plt.tight_layout(pad=0.5)

    ts = int(time.time())
    output_path = os.path.join(static_dir, f"graph_{ts}.png")
    for f in os.listdir(static_dir):
        if f.startswith("graph_") and f.endswith(".png"):
            try:
                os.remove(os.path.join(static_dir, f))
            except OSError:
                pass
    plt.savefig(output_path, format="png", dpi=150, facecolor="#0d1117", bbox_inches="tight")
    plt.close(fig)
    return output_path


@app.route("/graph", methods=["GET", "POST"])
def show_graph():
    output_path = generate_graph()
    filename = os.path.basename(output_path)
    graph_url = f"/static/{filename}"
    session["graph_url"] = graph_url
    return render_template(
        "index.html",
        processes=sorted(rag.processes),
        resources=sorted(rag.resources),
        graph_url=graph_url,
        cycle_path=cycle_path_string(rag),
        is_deadlock=rag.detect_deadlock(),
        error=None,
        success="Graph generated successfully.",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
