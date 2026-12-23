
import math

def minimax(depth, node, isMax, scores, targetDepth):

    # Base condition
    if depth == targetDepth:
        return scores[node]

    if isMax:
        return max(
            minimax(depth + 1, node * 2, False, scores, targetDepth),
            minimax(depth + 1, node * 2 + 1, False, scores, targetDepth)
        )

    else:
        return min(
            minimax(depth + 1, node * 2, True, scores, targetDepth),
            minimax(depth + 1, node * 2 + 1, True, scores, targetDepth)
        )


# Driver code
scores = [3, 5, 2, 9, 12, 5, 23, 23]

treeDepth = int(math.log2(len(scores)))

print("The optimal value is:", minimax(
    0, 0, True, scores, treeDepth
))
