# autograd-toy
This is just a toy project, it is not an efficient implementation of autograd and there could be bugs in it. 
It is an intuitive representation of a computational graph, it doesn't use tensors and only supports a few operations.

It calculates the gradient throw a recursive function, each node computes the partial derivative of the output/loss with respect to its own value, by exploring its adjacents forward nodes.
