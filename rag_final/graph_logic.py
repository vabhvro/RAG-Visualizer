"""Resource allocation graph data structures (processes, resources, directed edges)."""

import networkx as nx


class ResourceAllocationGraph:
    """
    A directed resource-allocation graph: processes may request resources;
    resources may be allocated to processes. Uses one node per name; a name
    cannot be both a process and a resource.
    """

    def __init__(self):
        # Directed edges model requests (process → resource) and allocations (resource → process).
        self.graph = nx.DiGraph()
        # Names of process nodes (subset of graph nodes).
        self.processes = set()
        # Names of resource nodes (subset of graph nodes).
        self.resources = set()

    def add_process(self, name):
        """Register a process and add it as a node in the graph."""
        if name in self.resources:
            raise ValueError(f"{name!r} is already a resource; use distinct names.")
        if name in self.processes:
            return
        self.processes.add(name)
        self.graph.add_node(name, kind="process")

    def add_resource(self, name):
        """Register a resource and add it as a node in the graph."""
        if name in self.processes:
            raise ValueError(f"{name!r} is already a process; use distinct names.")
        if name in self.resources:
            return
        self.resources.add(name)
        self.graph.add_node(name, kind="resource")

    def add_request(self, process, resource):
        """Add a request edge process → resource between existing or new nodes."""
        # Ensure both endpoints exist with the correct types
        self.add_process(process)
        self.add_resource(resource)
        # Directed edge from process to resource models a request
        self.graph.add_edge(process, resource, kind="request")

    def add_allocation(self, resource, process):
        """Add an allocation edge resource → process between existing or new nodes."""
        self.add_resource(resource)
        self.add_process(process)
        self.graph.add_edge(resource, process, kind="allocation")

    def reset(self):
        """Remove all processes, resources, and edges."""
        self.graph.clear()
        self.processes.clear()
        self.resources.clear()

    def remove_process(self, name):
        """Remove a process node and all incident edges. No-op if unknown or empty."""
        if not name or not isinstance(name, str):
            return
        name = name.strip()
        if not name or name not in self.processes:
            return
        self.processes.discard(name)
        if name in self.graph:
            self.graph.remove_node(name)

    def remove_resource(self, name):
        """Remove a resource node and all incident edges. No-op if unknown or empty."""
        if not name or not isinstance(name, str):
            return
        name = name.strip()
        if not name or name not in self.resources:
            return
        self.resources.discard(name)
        if name in self.graph:
            self.graph.remove_node(name)

    def _count_processes_in_cycle(self, cycle_nodes):
        """
        Count how many distinct process nodes appear in the given cycle.

        A 'deadlock' in OS terms requires CIRCULAR WAIT, which by Coffman's
        conditions must involve TWO OR MORE processes. A cycle that contains
        only one process (e.g. P1 -> R1 -> P1 where R1 is already held by P1)
        is NOT a deadlock -- the process is not waiting on anyone else.

        Args:
            cycle_nodes: ordered list of node names on the cycle (from get_cycle_nodes)

        Returns:
            int: number of distinct process names found in cycle_nodes
        """
        return sum(1 for node in cycle_nodes if node in self.processes)

    def get_cycle_nodes(self):
        """
        Return an ordered list of nodes on one directed cycle, or [] if none exists.

        NOTE: This method returns ALL graph cycles regardless of process count.
        The deadlock check is deliberately kept separate in detect_deadlock()
        so that visualization can still highlight the cycle path while the
        status banner correctly reflects whether it is a true deadlock.

        Uses nx.find_cycle on the directed graph (same condition as detect_deadlock).
        """
        if self.graph.number_of_nodes() == 0:
            return []
        try:
            edges = nx.find_cycle(self.graph)
        except nx.NetworkXNoCycle:
            return []
        if not edges:
            return []
        # edges: [(u0,u1), (u1,u2), ..., (uk-1, u0)] -- list unique vertices in order
        return [edges[0][0]] + [e[1] for e in edges[:-1]]

    def detect_deadlock(self):
        """
        Return True only if the graph contains a cycle that involves TWO OR MORE
        distinct processes -- the OS definition of deadlock (circular wait).

        WHY THE OLD LOGIC WAS WRONG
        ---------------------------
        The original implementation used:
            return not nx.is_directed_acyclic_graph(self.graph)

        This flags ANY directed cycle as a deadlock -- including the trivial
        single-process case:

            P1 -> R1 -> P1   (P1 requests R1, R1 is allocated to P1)

        This is NOT a deadlock. By Coffman's four necessary conditions, deadlock
        requires CIRCULAR WAIT among multiple processes. If only one process is
        in the cycle, no process is blocked waiting on another -- P1 already holds
        R1 and is simply requesting it again (or the graph models a hold-and-wait
        that self-resolves).

        THE FIX
        -------
        1. Detect whether any cycle exists (unchanged -- uses nx.find_cycle).
        2. Extract the cycle nodes and count how many are process nodes.
        3. Only report deadlock if that count is >= 2.

        This preserves all existing graph logic, visualization, and edge
        semantics. Only the final True/False decision changes.
        """
        if self.graph.number_of_nodes() == 0:
            return False

        # Step 1: Quick check -- if the graph is a DAG, no cycle at all.
        if nx.is_directed_acyclic_graph(self.graph):
            return False

        # Step 2: A cycle exists. Find its nodes.
        cycle_nodes = self.get_cycle_nodes()

        # Step 3: Count distinct PROCESS nodes in the cycle.
        #   - 0 processes  -> structurally impossible in a valid RAG
        #   - 1 process    -> single-process self-referential cycle; NOT a deadlock
        #   - 2+ processes -> true circular wait among multiple processes -> DEADLOCK
        processes_in_cycle = self._count_processes_in_cycle(cycle_nodes)

        return processes_in_cycle >= 2
