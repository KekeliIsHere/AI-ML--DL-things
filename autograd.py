import torch
#Steps
a= torch.tensor(3.0, requires_grad=True)
b = a**2
print(b)
#For the derivitave
b.backward()
print(a.grad)

#Next Level
c = torch.tensor(3.0, requires_grad=True)
d = c**2 + 2*c + 1
d.backward()#Derivative
print(c.grad)
#The backwards movement is Backpropagation,It efficiently computes how 
# #changes in each weight and bias affect the model’s overall error
print()
#Autograd With Vectors
e = torch.tensor([1.,2.,3.], requires_grad=True)
f = e * 2
print(f)
g = f.mean()
print(g)
g.backward()
print(e.grad)

#The 4 Autograd Must Know Commands.
#1.Enable gradients
h = torch.tensor(2.0, requires_grad=True)
#2.Do operations
i = h**2 + 3*h
#3.Backprop
i.backward()
    #Some notes btw. .backward() needs a scalar output. So when 
    # is a vector. You reduce it to like the mean or sum
#4.Get gradient
print(h.grad)


#Practicing 
#Practice 1
print()
# Creates a tensor x = 5 with gradients
# Computes y = 3x² + 2x
# Calls backward()
# Prints the gradient

x=torch.tensor(5.0,requires_grad=True)
y=3*x**2+2*x
y.backward()
print(x.grad)

#Practice 2
print()
# Compute gradients for:
# y = x³ + 4x²
# with
# x = 2
# Steps:
# Write the PyTorch code
# Run backward()
# Predict the gradient before printing it
x=torch.tensor(2.0,requires_grad=True)
y=x**3+4*x**2
y.backward()
#Prediction
##So the derivative is: 3x^2+8x
#So simple math will be 3(2)^2+8(2)
#My prediction is 28
print(x.grad)