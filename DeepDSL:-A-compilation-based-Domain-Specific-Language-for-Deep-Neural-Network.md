#DeepDSL Layer methods

### ```Layer.loss(y: VecDec)``` 

It returns a tensor to scalar function that computes the training loss, where ```y``` is an indicator matrix of size (N x K), N is the batch size, and K is the number classes. 

```y``` corresponds to the labels of the training data. For example, if the label of an image is 3 in a 10-class data set, then that label is represented as as indicator vector ```[0 0 0 1 0 0 0 0 0 0]```. 

An example use is ```Layer.loss(y) o log_softmax```, where ```log_softmax``` is a tensor function representing log softmax layer. 

### ```Layer.log_loss(y: VecDec)```

This is similar to ```Layer.loss(y)``` except that it computes log loss. 
An example use is ```Layer.log_loss(y) o softmax```, where ```softmax``` is a tensor function representing softmax layer. 

### ```Layer.precision(y: VecDec)```

It returns a tensor to scalar function that computes the top-1 accuracy and its ```y``` is similar to the ```y``` in ```Layer.loss(y)```.
An example use is ```Layer.precision(y)(network(x))```, where ```network``` is a tensor function representing a deep neural network and x is a tensor representing the training images.

### ```Layer.accuracy(y_label: VecData, top: Int)```

It turns a tensor to scalar function that computes the top-1 accuracy, where ```y_label``` is a vector of N labels (instead of the indicator matrix as in previous cases). 
It is more flexible. For example, ```Accuracy(network(x), y_label, 5)``` computes top-5 accuracy. 

### ```Layer.full(name: String, m: Int)```

This returns a tensor to tensor function that represents a fully connected layer with output dimension ```M```.
The weight parameter is initialized using Xavier initializer and bias is initialized to 0.

For example, if ```x``` is a N x 100 matrix, then ```Layer.full("fc", 80)(x)``` will return a N x 80 matrix. 

### ```Layer.full(name: String, m: Int, weight: Param, bias: Param)```

This also allows alternative initialization for weight and bias parameter.

For example, ```Layer.full("fc", 80, Param.gaussian(0.01f), Param.const(0.1f, 2, 0))``` initialize weight with Gaussian distribution with std 0.01 and bias with constant 0.1 and learn rate multiplier 2 and decay multiplier 0. 

### ```Layer.flatten(numOfDim: Int, cut: Int)```

This returns a tensor function that flattens the dimension cut, cut+1, .., numOfDim-1 of a tensor into one dimension and keeps the dimension 0, 1, .., cut-1.

For example ```Layer.flatten(4, 1)(x)``` flattens a 4-D tensor ```x``` into a 2-D tensor so that the dimension 0 of ```x``` is kept and dimension 1, 2, and 3 of ```x``` are flattened into 1 dimension.

### ```CudaLayer.softmax```

This returns a tensor function that represents a softmax layer.

### ```CudaLayer.log_softmax```

This returns a tensor function that represents a log_softmax layer.

### ```CudaLayer.convolv(name: String, kernelSize: Int, outputChannel: Int)```

This returns a tensor function that represents a convolution layer with ```kernelSize``` for width and height of the convolution kernel (or filter) and ```outputChannel``` for the size of the output channel.
Weights are initialized using Xavier initializer and bias is initialized to 0. 

### ```CudaLayer.convolv(name: String, kernelSize: Int, outputChannel: Int, stride: Int, padding: Int)```

This has additional stride and padding parameters but otherwise the same as the previous method.

### ```CudaLayer.convolv(name: String, kernelSize: Int, outputChannel: Int, stride: Int, padding: Int, weight: Param, bias: Param)```

This has additional weight and bias parameters to specify the initialization of weights and biases (see the example in Layer.full method) but otherwise the same as the previous method.

### ```CudaLayer.max_pool(k: Int)```

This returns a tensor function that represents a max pooling layer with a k x k kernel, stride k, and padding 0. 

### ```CudaLayer.max_pool(k: Int, stride: Int, padding: Int)```

This has additional stride and padding parameters but otherwise the same as the previous method.

### ```CudaLayer.av_pool(k: Int, stride: Int, padding: Int)```

This returns a tensor function that represents an average pooling layer with with a k x k kernel and specific stride and padding.

### ```CudaLayer.tanh(n: Int)```, ```CudaLayer.sigmoid(n: Int)```, ```CudaLayer.relu(n: Int)```, ```CudaLayer.clipped_relu(n: Int)``` 

These are activation functions with ```n``` dimensions.
For example, CudaLayer.relu(4) and CudaLayer.relu(2) represent ReLU layers with 4 and 2 dimensional tensors as inputs respectively.

### ```CudaLayer.lrn(N: Int, alpha: Double, beta: Double)```

This returns a tensor function that represents a local response normalization layer.

### ```CudaLayer.dropout(n: Int, ratio: Float)```

This returns a tensor function that represents a dropout layer.

### ```CudaLayer.batch_norm(name: Int, gamma: Float, beta: Float)```

This returns a tensor function that represents a batch normalization layer. The first parameter is a string name to the layer. We need to uniquely name each batch normalization layer since its running mean and variance need to be saved after training. The parameter ```gamma``` and ```beta``` may also be called scale and bias.

### ```CudaLayer.concat(lst: Vec*)```

This method returns a tensor that represents the concatenation of a list of tensors -- ```lst``` (note that the type of tensor in DeepDSL is ```Vec```). 

