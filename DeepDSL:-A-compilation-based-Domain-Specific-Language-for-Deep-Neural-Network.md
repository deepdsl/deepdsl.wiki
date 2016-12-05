#DeepDSL Layer methods

### Layer.loss(y) 

It returns a tensor to scalar function that computes the training loss, where ```y``` is an indicator matrix of size (N x K), N is the batch size and K is the number classes. 

```y``` corresponds to the labels of the training data. For example, if the label of an image is 3 in a 10-class data set, then that label is represented as in indicator vector in ```y``` of the form ```[0 0 1 0 0 0 0 0 0 0]```. 

An example use is ```Layer.loss(y) o log_softmax```, where ```log_softmax``` is a tensor function representing log softmax layer. 

### Layer.log_loss(y)

This is similar to ```Layer.loss(y)``` except that it computes log loss. 
An example use is ```Layer.log_loss(y) o softmax```, where ```softmax``` is a tensor function representing softmax layer. 

### Layer.precision(y)

It returns a tensor to scalar function that computes the top-1 accuracy and its ```y``` is similar to the ```y``` in ```Layer.loss(y)```.
An example use is ```Layer.precision(y)(network(x))```, where ```network``` is a tensor function representing a deep neural network and x is a tensor representing the training images.

### Accuracy(y_label, network(x), 1)

This is an expression that computes the top-1 accuracy, where ```y_label``` is a vector of N labels (instead of the indicator matrix as in previous cases). 
It is more flexible. For example, ```Accuracy(y_label, network(x), 5)``` computes top-5 accuracy. 

### Layer.full(name, m)

This returns a tensor to tensor function that represents a fully connected layer with output dimension ```M```.
The weight parameter is initialized using Xavier algorithm and bias is initialized as 0.

For example, if ```x``` is a N x 100 matrix, then ```Layer.full("fc", 80)(x)``` will return a N x 80 matrix. 

### Layer.full(name, m, weight, bias)

This also allows alternative initialization for weight and bias parameter.

For example, ```Layer.full("fc", 80, Param.gaussian(0.01f), Param.const(0.1f, 2, 0))``` initialize weight with Gaussian distribution with std 0.01 and bias with constant 0.1 and learn rate multiplier 2 and decay multiplier 0. 

### Layer.flatten(numOfDim, cut)

This returns a tensor function that flattens the dimension cut, cut+1, .., numOfDim-1 of a tensor into one dimension and keeps the dimension 0, 1, .., cut-1.

For example ```Layer.flatten(4, 1)(x)``` flattens a 4-D tensor ```x``` into a 2-D tensor so that the dimension 0 of ```x``` is kept and dimension 1, 2, and 3 of ```x``` are flattened into 1 dimension.