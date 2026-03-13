import torch
#Basic Tensor Stuff
a = torch.tensor([1,2,3])
b = torch.tensor([4,5,6])
c=torch.tensor([[1,2,3],[4,5,6]])
d = torch.tensor([[1,2],[3,4]])
e = torch.tensor([[5,6],[7,8]])

print(a+b)
print(a*b)
print(c*2)

print(d + e)
print(torch.matmul(d, e))
print(d @ e)   # same as torch.matmul(x, y)
#Little Note
    #(m × n) @ (n × p) → (m × p)

#Random Tensors:
    #Random tensors are used to initialize neural network weights.

f = torch.rand(2,2)#The things inside are the size of the matrix. 
#The rand makes it random numbers between 0 and 1
print(f)

g = torch.randn(3,3)#Normal distribution
print(g)

h = torch.randint(0,10,(3,3))#Random integers
print(h)

#Reshaping Tnesors:
    #Reshaping is very common when preparing data for neural networks.
i = torch.arange(8)
print(i)
j = i.reshape(2,4)
print(j)

#Transpose
k = torch.rand(3,2)
print(k)
print(k.T)
#From 3x2 → 2x3

# Try writing code that:
# Creates a random tensor (4x4)
# Reshapes it into 2x8
# Multiplies it by another 8x3 tensor
# Prints the final shape

l=torch.rand(4,4)
print(l)
l=l.reshape(2,8)
print(l)
print(torch.matmul(l,torch.rand(8,3)))

#Tensor Indexing
m = torch.tensor([[1,2,3],[4,5,6]])

print(m[0])      # first row
print(m[:,1])    # second column
print(m[1,2])    # specific element

#Broadcasting
n = torch.tensor([[1,2,3],[4,5,6]])
o = torch.tensor([1,1,1])
print(m + o)