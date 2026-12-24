
# Depth First Search (DFS)

graph = {
    '5': ['3', '7'],
    '3': ['2', '4'],
    '7': ['8'],
    '2': [],
    '4': ['8'],
    '8': []
}

def dfs(graph, start):
    visited = set()
    stack = [start]

    while stack:
        node = stack.pop()

        if node not in visited:
            print(node, end=" ")
            visited.add(node)

            # Reverse to maintain left-to-right traversal
            stack.extend(reversed(graph[node]))


# Driver code
print("Following is the Depth-First Search:")
dfs(graph, '5')
