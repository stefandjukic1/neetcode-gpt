# NeetCode GPT: ML from scratch

My solutions to the NeetCode machine learning problems, working step by step from the basics toward building a GPT model

## Progress
| Topic | File | What I learned |
| --- | --- | --- |
| Gradient descent | `foundations/gradient_descent.py` | An algorithm that minimizes the cost by finding the best parameters. Parameters move opposite to the gradient, and the learning rate controls the step size. |
| Sigmoid, ReLU | `foundations/activations.py` | Activation functions: sigmoid squashes values into (0, 1) for binary classification; ReLU sets negative values to 0 and is used in hidden layers. |
| Softmax | `foundations/softmax.py` | An activation function that turns logits into probabilities that sum to 1, used in the output layer for multi-class classification. Subtracting the max logit first prevents overflow. |
| Cross-entropy loss | `foundations/loss.py` | Measures how wrong the predicted probabilities are. Binary version for two classes, categorical for multiple classes. |
| Linear regression (forward) | `foundations/linear_regression.py` | Predicts values by multiplying features with weights (no loop, `np.matmul`), and measures error with MSE. |
## Tech:
Python, NumPy
