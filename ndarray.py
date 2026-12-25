
import numpy as np

# 1. Using np.array()
print("1. Using np.array()")

a = np.array([1, 2, 3, 4, 5])
print("1D Array:", a)

b = np.array([[1, 2, 3], [4, 5, 6]])
print("2D Array:\n", b)


# 2. Using zeros(), ones(), empty(), random()
print("\n2. Using zeros(), ones(), empty(), random()")

print("Zeros Array:")
print(np.zeros((2, 3)))

print("Ones Array:")
print(np.ones((2, 3)))

print("Empty Array:")
print(np.empty((2, 3)))

print("Random Array:")
print(np.random.rand(2, 3))


# 3. Using np.arange()
print("\n3. Using np.arange()")

arr = np.arange(1, 11, 2)
print("Array:", arr)


# 4. Using np.linspace()
print("\n4. Using np.linspace()")

arr = np.linspace(1, 10, 5)
print("Array:", arr)


# Array Dimensions
print("\n5. Array Dimensions")

x = np.array(42)
y = np.array([1, 2, 3, 4, 5])
z = np.array([[1, 2, 3], [4, 5, 6]])
w = np.array([[[1, 2, 3], [4, 5, 6]],
              [[1, 2, 3], [4, 5, 6]]])

print("x dimensions:", x.ndim)
print("y dimensions:", y.ndim)
print("z dimensions:", z.ndim)
print("w dimensions:", w.ndim)
