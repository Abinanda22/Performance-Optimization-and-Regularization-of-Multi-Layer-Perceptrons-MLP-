[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/svxjVvEb)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=18441896&assignment_repo_type=AssignmentRepo)
# COSC 4337 - Data Science II 
## MLP Assignment ##

### Due Date: March 2, 11:59 PM ###

#### The goal of this assignment is to implement a multiclass classification task using the MLP model. 
Building on the multiclass classification example discussed in class 
for classifying handwritten digits and the use of the MNIST dataset (https://git-disl.github.io/GTDLBench/datasets/mnist_datasets/), 
you are to build a three layer feedforward network:
```math
x \rightarrow h^{1} \rightarrow h^{2} \rightarrow p(y|h^{2}).
```
where x is the input, h<sup>1</sup> and h<sup>2</sup> are the hidden layers, and p(y|h<sup>2</sup>) is the output layer.

### Assignment Description
**Model and Training:**

The hidden layers $h^{1}$ and $h^{2}$ have dimensions $500$.  You are to train the network
for $250$ epochs and test the classification error.  Do no use regularizations.  Use the sigmoid activation function 
for the hidden layers and the softmax activation function for the output layer.  Use the SGD optimizer with a learning 
rate of $0.01$ and a batch size of $1000$.  Set the validation split to $0.4$.  Use the cross entropy loss function.

### Assignment Tasks ###
1. Plot the cross entropy loss on the batches and also plot the classification error on the validation data.

2. Repeat the experiment with the following changes:
   - Use the ReLU activation function for the hidden layers and the softmax activation function for the output layer.
   - Use the $L_{2}$ regularization with a lambda of $0.01$.
   - Use dropout with a probability of $0.5$ for each of the two hidden layers. (https://keras.io/api/layers/regularization_layers/dropout/)
   - User early stopping based on monitoring the validation loss.  Set the patience to $1$ epochs. (https://keras.io/api/callbacks/early_stopping/)

3. Compare all results and discuss the differences in the performance of the models. 
   - Discuss the effect of using different activation functions, $L_{2}$ regularization, and dropout on the performance of the model.
   - Discuss the effect of early stopping on the training process and final accuracy of the model.

## Deliverables
Starting with the given `mlp.py` file, you are to implement the following:
- Implement the MLP model with the specified architecture and training processes.
- Implement appropriate plotting for comparative evaluation of results.
- Ensure adequate commenting and documentation of your code.
- Discussion of the results in a report.
*Please note that your report should be brief, essentially summarizing your findings and insights from the experiments in no more than 10-15 sentences.*

## Submission Instructions
Please push and commit your developed solution to the github repository. 
Please ensure that your Github username, name, and PSID are filled in at the start of the file. 
Please ensure that all required plots are generated while running your solution.
Please ensure that your code is well commented to explain the implementation and the logic behind it.

