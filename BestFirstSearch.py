
from queue import PriorityQueue

# Number of vertices
v = 14

# Create graph
graph = [[] for i in range(v)]

# Best First Search Algorithm
def best_first_search(source, target, n):

    visited = [False] * n
    pq = PriorityQueue()

    # Insert source node
    pq.put((0, source))
    visited[source] = True

    print("Best First Search Traversal:")

    while not pq.empty():

        cost, u = pq.get()

        print(u, end=" ")

        # Check target node
        if u == target:
            print("\nTarget node found!")
            return

        # Visit adjacent nodes
        for neighbour, edge_cost in graph[u]:

            if not visited[neighbour]:

                visited[neighbour] = True
                pq.put((edge_cost, neighbour))

    print("\nTarget node not found!")


# Function to add edges
def addedge(x, y, cost):

    graph[x].append((y, cost))
    graph[y].append((x, cost))


# Add edges to graph
addedge(0, 1, 3)
addedge(0, 2, 6)
addedge(0, 3, 5)
addedge(1, 4, 9)
addedge(1, 5, 8)
addedge(2, 6, 12)
addedge(2, 7, 14)
addedge(3, 8, 7)
addedge(8, 9, 5)
addedge(8, 10, 6)
addedge(9, 11, 1)
addedge(9, 12, 10)
addedge(9, 13, 2)


# Source and target nodes
source = 0
target = 9

# Call Best First Search
best_first_search(source, target, v)
