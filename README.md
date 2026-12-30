# autograd-toy
A header only, simple small autograd library in C
It is meant to be an easy to read implementation, useful to build intuition on the topic of deep learning.

## To be clear...
This is just a toy project, it is not an efficient implementation of autograd and there could be bugs in it. 
It is an intuitive representation of a computational graph, it doesn't use tensors and only supports a few operations.
The library is done without any reference, the interface is then probably poorly done or at least very different than what you might see in other libraries.
It calculates the gradient throw a recursive function, each node computes the partial derivative of the output/loss with respect to its own value, by exploring its adjacents forward nodes.

## To use the library:
define AUTOGRAD_TOY_IMPLEMENTATION and include autogradtoy.h.
