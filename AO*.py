
# AO* Algorithm

def cost(H, conditions, weight=1):
    costs = {}

    for condition_type, nodes in conditions.items():

        if condition_type == 'AND':
            path = ' AND '.join(nodes)
            total_cost = sum(H[node] + weight for node in nodes)
            costs[path] = total_cost

        elif condition_type == 'OR':
            for node in nodes:
                costs[node] = H[node] + weight

    return costs


def update_cost(H, Conditions, weight=1):
    updated_cost = {}

    # Process nodes in reverse order
    for node in reversed(list(Conditions.keys())):

        node_costs = cost(H, Conditions[node], weight)

        if node_costs:
            H[node] = min(node_costs.values())
            updated_cost[node] = node_costs

        print(node, ":", Conditions[node], ">>>", node_costs)

    return updated_cost


def shortest_path(start, updated_cost):
    if start not in updated_cost:
        return start

    min_cost = min(updated_cost[start].values())

    for path, value in updated_cost[start].items():

        if value == min_cost:

            # AND path
            if ' AND ' in path:
                nodes = path.split(' AND ')
                sub_paths = [
                    shortest_path(node, updated_cost)
                    for node in nodes
                ]
                return start + " <-- (" + " + ".join(sub_paths) + ")"

            # OR path
            else:
                return start + " <-- " + shortest_path(
                    path, updated_cost
                )

    return start


# Example graph
H = {
    'A': -1, 'B': 5, 'C': 2, 'D': 4,
    'E': 7, 'F': 9, 'G': 3, 'H': 0,
    'I': 0, 'J': 0
}

Conditions = {
    'A': {'OR': ['B'], 'AND': ['C', 'D']},
    'B': {'OR': ['E', 'F']},
    'C': {'OR': ['G'], 'AND': ['H', 'I']},
    'D': {'OR': ['J']}
}

weight = 1

print("Updated Cost:")
Updated_cost = update_cost(H, Conditions, weight)

print("*" * 75)

print("Shortest Path:")
print(shortest_path('A', Updated_cost))

print("\nFinal Heuristic Values:")
print(H)
