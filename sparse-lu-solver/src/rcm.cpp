#include "rcm.hpp"

#include <algorithm>
#include <iterator>
#include <numeric>

namespace {

using Graph = std::vector<std::vector<int>>;

// Undirected graph of the pattern of A + A^T, without self loops.
Graph patternGraph(const CSR& A) {
    const CSR At = A.transpose();
    Graph g(A.n);
    for (int i = 0; i < A.n; ++i) {
        std::set_union(A.colind.begin() + A.rowptr[i], A.colind.begin() + A.rowptr[i + 1],
                       At.colind.begin() + At.rowptr[i], At.colind.begin() + At.rowptr[i + 1],
                       std::back_inserter(g[i]));
        g[i].erase(std::remove(g[i].begin(), g[i].end(), i), g[i].end());
    }
    return g;
}

// BFS from s. Returns its depth (eccentricity) and sets `last` to a minimum-degree node in the
// deepest level. `level` is scratch space that must be -1 everywhere on entry; it is restored on exit.
int eccentricity(const Graph& g, const std::vector<int>& deg, int s, std::vector<int>& level, int& last) {
    std::vector<int> queue{s};
    level[s] = 0;
    for (size_t head = 0; head < queue.size(); ++head)
        for (int v : g[queue[head]])
            if (level[v] < 0) {
                level[v] = level[queue[head]] + 1;
                queue.push_back(v);
            }
    const int depth = level[queue.back()];
    last = queue.back();
    for (int u : queue)
        if (level[u] == depth && deg[u] < deg[last]) last = u;
    for (int u : queue) level[u] = -1;
    return depth;
}

}  // namespace

std::vector<int> reverseCuthillMcKee(const CSR& A) {
    const int n = A.n;
    const Graph g = patternGraph(A);
    std::vector<int> deg(n);
    for (int i = 0; i < n; ++i) deg[i] = static_cast<int>(g[i].size());
    auto lowerDegree = [&](int a, int b) { return deg[a] < deg[b]; };

    std::vector<int> seeds(n);
    std::iota(seeds.begin(), seeds.end(), 0);
    std::stable_sort(seeds.begin(), seeds.end(), lowerDegree);  // seed each component from a low-degree node

    std::vector<int> order;
    order.reserve(n);
    std::vector<char> visited(n, 0);
    std::vector<int> level(n, -1);

    for (int seed : seeds) {
        if (visited[seed]) continue;

        // Move the start node towards the periphery: hop to the far end of the BFS tree
        // while that increases the depth (George-Liu pseudo-peripheral node heuristic).
        int root = seed, far;
        int depth = eccentricity(g, deg, root, level, far);
        for (;;) {
            int far2;
            const int d = eccentricity(g, deg, far, level, far2);
            if (d <= depth) break;
            root = far;
            depth = d;
            far = far2;
        }

        // Cuthill-McKee: BFS that enqueues each node's unvisited neighbours by increasing degree.
        size_t head = order.size();
        order.push_back(root);
        visited[root] = 1;
        while (head < order.size()) {
            const int u = order[head++];
            const size_t first = order.size();
            for (int v : g[u])
                if (!visited[v]) {
                    visited[v] = 1;
                    order.push_back(v);
                }
            std::sort(order.begin() + first, order.end(), lowerDegree);
        }
    }
    std::reverse(order.begin(), order.end());  // the "reverse" in RCM: usually gives less fill
    return order;
}
