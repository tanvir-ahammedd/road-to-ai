# Artificial Neural Network (ANN): Intuition and Learning

> **Big idea in one line:** a network makes a guess (forward propagation), measures how wrong it is (loss), and corrects its weights from the output side back to the input side (backward propagation), again and again.

## Contents

1. From perceptron to ANN
2. Who developed backpropagation?
3. The example dataset
4. Network architecture
5. Notation
6. Forward propagation: the two steps
7. Hidden layer, worked out
8. Output layer, worked out
9. The sigmoid function and neuron activation
10. Loss function
11. Backward propagation
12. The training loop
13. Loss function vs cost function
14. Optimizers
15. Python code, line by line
16. Revision sheet

> Boxes marked **Added** or **Correction** go beyond or fix the lecture wording.

---

## 1. From perceptron to ANN

### What the single-layer perceptron did

- Performed only the **forward** steps.
- Compared the output with a **threshold** to give 1 or 0.
- If the answer did not match, the weights were changed and the forward steps repeated.

### The problem

- It can only draw a linear boundary.
- It has no way to train hidden layers.

### The solution

A **multi-layer perceptron (MLP)**, also called a **multilayer neural network** or **Artificial Neural Network (ANN)**. It relies on:

1. **Forward propagation**
2. **Loss function**
3. **Backward propagation**
4. **Optimizers**
5. **Activation functions**

Together these let the weights change **efficiently**, so the model trains much faster than by trial and error.

---

## 2. Who developed backpropagation?

- The lecture credits **Geoffrey Hinton**, often called the "godfather of deep learning". His research is well worth reading.
- Backpropagation is what made training deep networks practical.

> **Correction:** Hinton did not invent it alone. It became widely known through a 1986 paper by **David Rumelhart, Geoffrey Hinton and Ronald Williams**. The underlying mathematics had been developed earlier by others, including Seppo Linnainmaa and Paul Werbos.

---

## 3. The example dataset

We predict whether a student passes.

| Feature | Symbol | Meaning | First record |
|---|---|---|---|
| IQ | x₁ | IQ of the student | 95 |
| Study hours | x₂ | Hours studied per day | 4 |
| Play hours | x₃ | Hours played per day | 4 |
| Result | y | 1 = pass, 0 = fail | 1 |

- Three input features, so **three input nodes**.
- Records are fed to the network **one at a time** in this example.

---

## 4. Network architecture

```mermaid
flowchart LR
    x1["x1 : IQ = 95"] -- "w1" --> h
    x2["x2 : Study = 4"] -- "w2" --> h
    x3["x3 : Play = 4"] -- "w3" --> h
    b1["1"] -- "b1" --> h
    h["Hidden neuron<br/>output O1"] -- "w4" --> o["Output neuron<br/>output O2 = y_hat"]
    b2["1"] -- "b2" --> o
    o --> L["Loss compared with y"]
```

| Layer | Neurons | Job |
|---|---|---|
| Input layer | 3 | Passes the features forward, no calculation |
| Hidden layer | 1 | Builds an intermediate value from the inputs |
| Output layer | 1 | Produces the prediction |

### Counting layers

- The input layer is **not counted**.
- This is a **two-layer neural network**: one hidden layer and one output layer.
- A real network can have **any number of hidden layers** and **any number of neurons** in each.

> **Correction:** the lecture sometimes calls the output neuron "hidden layer two". It is the **output layer**. This network has only **one** hidden layer.

### Bias

- Each computing neuron gets its own bias: **b₁** for the hidden neuron, **b₂** for the output neuron.
- Picture each bias as a weight on a constant input of 1.
- Biases are learned, just like weights.

**Analogy:** the network is a small assembly line. The first worker combines the raw materials, the second worker finishes the product, and an inspector (the loss) says how far it is from what was ordered.

---

## 5. Notation

| Symbol | Meaning |
|---|---|
| x₁, x₂, x₃ | Input features |
| w₁, w₂, w₃ | Weights from inputs to the hidden neuron |
| w₄ | Weight from hidden neuron to output neuron |
| b₁, b₂ | Biases |
| z₁, z₂ | Weighted sums (before activation) |
| O₁, O₂ | Neuron outputs (after activation) |
| ŷ | Predicted output, equal to O₂ |
| y | Actual output |

### Starting values (chosen randomly)

$$
w_1 = 0.01, \quad w_2 = 0.02, \quad w_3 = 0.03
$$

$$
b_1 = 0.001
$$

$$
w_4 = 0.02, \quad b_2 = 0.03
$$

Good **weight initialisation** matters. The different techniques are a later topic.

---

## 6. Forward propagation: the two steps

**Forward propagation** means passing the inputs through the network, layer by layer, to get a prediction.

**Every** neuron in the hidden and output layers performs the same two steps.

### Step 1: weighted sum plus bias

$$
z = \sum_{i=1}^{n} w_ix_i + b
$$

The same thing in vector form:

$$
z = w^{T}x + b
$$

Here w and x are lists (vectors) of numbers. wᵀx means "multiply matching entries and add them".

> **Correction:** once you write wᵀx, no summation sign is needed. The product already includes the sum.

### Step 2: activation

$$
O = f(z)
$$

In this lecture f is the **sigmoid** function:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

> **Correction:** the spoken formula sounds like "one plus one plus e to the minus z". The correct form is **one divided by** (1 + e⁻ᶻ).

---

## 7. Hidden layer, worked out

### Step 1

$$
z_1 = x_1w_1 + x_2w_2 + x_3w_3 + b_1
$$

$$
z_1 = (95)(0.01) + (4)(0.02) + (4)(0.03) + (0.001)(1)
$$

$$
z_1 = 0.95 + 0.08 + 0.12 + 0.001
$$

$$
z_1 = 1.151
$$

> **Correction:** the bias is stated as both 0.001 and 0.01 in the audio. The result 1.151 shows it is **0.001**.

### Step 2

$$
O_1 = \sigma(z_1)
$$

$$
O_1 = \frac{1}{1 + e^{-1.151}}
$$

$$
O_1 = \frac{1}{1 + 0.3163}
$$

$$
O_1 \approx 0.7597
$$

The lecture rounds this to 0.759.

---

## 8. Output layer, worked out

The hidden output O₁ is now the **input** to the output neuron.

### Step 1

$$
z_2 = O_1w_4 + b_2
$$

$$
z_2 = (0.759)(0.02) + 0.03
$$

$$
z_2 = 0.01518 + 0.03
$$

$$
z_2 = 0.04518
$$

### Step 2

$$
O_2 = \frac{1}{1 + e^{-0.04518}}
$$

$$
O_2 \approx 0.51129
$$

### The prediction

$$
\hat{y} = O_2 \approx 0.511
$$

Forward propagation for the first record is complete.

### Summary of the flow

```text
(95, 4, 4) ──► z1 = 1.151 ──► O1 = 0.759 ──► z2 = 0.045 ──► y_hat = 0.511
```

---

## 9. The sigmoid function and neuron activation

```text
 σ(z)
 1.0 |                      ___------
     |                  _--
 0.5 |- - - - - - - - -●
     |             __-
 0.0 |------___----
     └─────────────────┼───────────── z
                       0
```

- Accepts **any** number z.
- Always returns a value **between 0 and 1**.
- σ(0) = 0.5.

### Activating and deactivating neurons

**Analogy:** a hot object is placed on one hand.

- The neurons connected to that hand **activate** and send the signal, so you pull that hand away.
- The neurons for the other hand stay **inactive**, because they have no role here.
- This works because the connections have the **right weights**.

In a network:

- Output near **1**: the neuron is strongly activated.
- Output near **0**: the neuron is nearly inactive.

> **Added:** sigmoid is not an on/off switch. It gives a smooth level between 0 and 1, like a dimmer. That smoothness matters, because backpropagation needs to know how the output changes when a weight changes slightly.

### What if there were no activation function? (added)

Stacked layers would collapse into a single linear calculation, and the hidden layer would add no new power.

Other activation functions, such as **ReLU**, and when to use each, come later.

---

## 10. Loss function

The **loss function** measures how far the prediction is from the truth.

### The simple difference

$$
y - \hat{y} = 1 - 0.51129
$$

$$
y - \hat{y} = 0.48871
$$

> **Correction:** the audio mentions 0.41 and 4.49. The correct difference is about **0.49**.

### Squared error

$$
L = (y - \hat{y})^2
$$

$$
L = (0.48871)^2
$$

$$
L \approx 0.2388
$$

So 0.49 is the **difference**, and 0.24 is the **squared error loss**.

### Why square it?

- Positive and negative errors cannot cancel each other.
- Big mistakes are punished much more than small ones.
- It is smooth, so we can calculate a slope from it.

### Reading the result

- The target is 1 and we predicted about 0.51, so the error is large.
- **The goal of training is to reduce the loss.**
- The only things we can change are the **weights and biases**.

> **Added:** squared error keeps the arithmetic easy. For binary classification with a sigmoid output, **binary cross-entropy** is the usual choice:

$$
L = -\left[ y \log(\hat{y}) + (1 - y)\log(1 - \hat{y}) \right]
$$

---

## 11. Backward propagation

**Backward propagation** sends information about the error from the output back towards the input, so every weight can be updated.

### Order of work

```mermaid
flowchart RL
    L["Loss"] --> w4["Update w4 and b2"]
    w4 --> w123["Update w1, w2, w3 and b1"]
```

1. First the weights nearest the output (w₄).
2. Then the earlier weights (w₁, w₂, w₃).

**Analogy:** a wrong product leaves a factory. You first ask what the last worker did, then trace the responsibility back to earlier workers.

The lecture saves the update formula for the next video. The preview below is **added**, so you can see one full cycle.

### Preview: the update rule (added)

$$
w^{\text{new}} = w^{\text{old}} - \eta \frac{\partial L}{\partial w}
$$

- **∂L/∂w** (the gradient): how much the loss changes when this weight changes a little.
- **η**: the learning rate, which sets the step size. We use η = 1 here.
- **Minus sign**: move in the direction that lowers the loss.

### The chain rule for w₄

w₄ affects z₂, which affects ŷ, which affects L.

$$
\frac{\partial L}{\partial w_4} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z_2} \cdot \frac{\partial z_2}{\partial w_4}
$$

The three pieces:

$$
\frac{\partial L}{\partial \hat{y}} = -2(y - \hat{y})
$$

$$
\frac{\partial \hat{y}}{\partial z_2} = \hat{y}(1 - \hat{y})
$$

$$
\frac{\partial z_2}{\partial w_4} = O_1
$$

Put in the numbers:

$$
\frac{\partial L}{\partial w_4} = (-0.9774)(0.2499)(0.7597)
$$

$$
\frac{\partial L}{\partial w_4} \approx -0.1855
$$

Update:

$$
w_4^{\text{new}} = 0.02 - (1)(-0.1855)
$$

$$
w_4^{\text{new}} \approx 0.2055
$$

### The chain rule for w₁

w₁ is one layer further back, so the chain is longer.

$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z_2} \cdot \frac{\partial z_2}{\partial O_1} \cdot \frac{\partial O_1}{\partial z_1} \cdot \frac{\partial z_1}{\partial w_1}
$$

$$
\frac{\partial L}{\partial w_1} = (-0.9774)(0.2499)(0.02)(0.1826)(95)
$$

$$
\frac{\partial L}{\partial w_1} \approx -0.0847
$$

$$
w_1^{\text{new}} = 0.01 - (1)(-0.0847)
$$

$$
w_1^{\text{new}} \approx 0.0947
$$

Here w₄ = 0.02 is the **old** value. All gradients are calculated first, then all weights are updated together.

### All updated values

| Parameter | Old | New (approx.) |
|---|---|---|
| w₁ | 0.01 | 0.0947 |
| w₂ | 0.02 | 0.0236 |
| w₃ | 0.03 | 0.0336 |
| b₁ | 0.001 | 0.0019 |
| w₄ | 0.02 | 0.2055 |
| b₂ | 0.03 | 0.2742 |

### Did it help?

Running forward propagation again on the same record:

| | Before | After one update |
|---|---|---|
| Prediction ŷ | 0.511 | 0.618 |
| Loss | 0.239 | 0.146 |

The prediction moved towards 1 and the loss fell.

> **Added:** w₁ changed far more than w₂ and w₃ because its input (95) is much larger than theirs (4). This is why features are usually **scaled** before training.

---

## 12. The training loop

```mermaid
flowchart TD
    A["Initialise weights and biases"] --> B["Take an input record"]
    B --> C["Forward propagation"]
    C --> D["Calculate loss"]
    D --> E["Backward propagation"]
    E --> F["Optimizer updates weights"]
    F --> G{"Loss low enough?"}
    G -- "No" --> B
    G -- "Yes" --> H["Training done"]
```

1. Send the first record forward.
2. Calculate its loss.
3. Propagate backward and update the weights.
4. Send the next record, using the **updated** weights.
5. Repeat until the loss is acceptably small.

**Added terms:**

- **Iteration:** one weight update.
- **Epoch:** one pass through the whole dataset.
- In practice, training stops when the loss stops improving, often judged on data not used for training. The loss rarely reaches exactly zero.

---

## 13. Loss function vs cost function

### Loss function: one record

$$
L = (y - \hat{y})^2
$$

Calculate the error for one point, then update the weights.

### Cost function: many records

$$
J = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

Pass all the points, combine their errors, then update the weights **once**.

> **Added:** the cost is usually the **average**, called Mean Squared Error:

$$
J = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

### Small example (added)

Suppose three records have losses 0.24, 0.10 and 0.02.

$$
J = \frac{0.24 + 0.10 + 0.02}{3}
$$

$$
J = 0.12
$$

### Three ways to schedule updates (added)

| Method | Records per update | Advantage | Disadvantage |
|---|---|---|---|
| Stochastic gradient descent | 1 | Frequent, quick updates | Noisy path |
| Batch gradient descent | All | Smooth, stable | Slow and memory-heavy on large data |
| Mini-batch gradient descent | A small group | Balance of both | Batch size must be chosen |

**Analogy:** loss is your mark on one question. Cost is your average over the whole exam.

---

## 14. Optimizers

An **optimizer** is the method that updates the weights to reduce the loss.

> **Precision note:** the two jobs are different.
> - **Backpropagation** calculates the gradients (who is responsible, and by how much).
> - The **optimizer** uses those gradients to change the weights.

**Analogy:** you are walking downhill in fog. Backpropagation tells you the slope under your feet. The optimizer decides how to take the step.

Examples to study later (added): Gradient Descent, SGD, Momentum, RMSProp, Adam.

---

## 15. Python code, line by line (added)

This reproduces one forward pass, one backward pass and a second forward pass.

```python
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

x = [95, 4, 4]
y = 1
w = [0.01, 0.02, 0.03]
b1 = 0.001
w4 = 0.02
b2 = 0.03
lr = 1.0

def forward(w, b1, w4, b2):
    z1 = sum(wi * xi for wi, xi in zip(w, x)) + b1
    o1 = sigmoid(z1)
    z2 = w4 * o1 + b2
    o2 = sigmoid(z2)
    return z1, o1, z2, o2

z1, o1, z2, o2 = forward(w, b1, w4, b2)
loss = (y - o2) ** 2
print(f"z1={z1:.5f} o1={o1:.5f} z2={z2:.5f} y_hat={o2:.5f} loss={loss:.5f}")

delta2 = -2 * (y - o2) * o2 * (1 - o2)
delta1 = delta2 * w4 * o1 * (1 - o1)

grad_w4 = delta2 * o1
grad_b2 = delta2
grad_w = [delta1 * xi for xi in x]
grad_b1 = delta1

w4 -= lr * grad_w4
b2 -= lr * grad_b2
w = [wi - lr * g for wi, g in zip(w, grad_w)]
b1 -= lr * grad_b1

new_o2 = forward(w, b1, w4, b2)[3]
print(f"new y_hat={new_o2:.5f} new loss={(y - new_o2) ** 2:.5f}")
```

### Output

```text
z1=1.15100 o1=0.75969 z2=0.04519 y_hat=0.51130 loss=0.23883
new y_hat=0.61769 new loss=0.14616
```

The last digits differ slightly from the hand calculation because the code does not round O₁ to 0.759.

### Explanation

| Code | Why it exists | If removed |
|---|---|---|
| `import math` | Gives access to the exponential function | `math.exp` fails |
| `def sigmoid(z)` | Defines the activation function | Neurons cannot activate |
| `return 1 / (1 + math.exp(-z))` | The sigmoid formula | The function returns nothing |
| `x = [95, 4, 4]` | The first record's features | No input |
| `y = 1` | The true answer | Loss cannot be calculated |
| `w = [...]` | The three input-to-hidden weights | z₁ cannot be calculated |
| `b1 = 0.001` | Hidden neuron's bias | `forward` has no hidden bias |
| `w4 = 0.02` | Hidden-to-output weight | The layers are not connected |
| `b2 = 0.03` | Output neuron's bias | `forward` has no output bias |
| `lr = 1.0` | Learning rate | No step size for updates |
| `def forward(...)` | Packages forward propagation for reuse | You would write it twice |
| `z1 = sum(...) + b1` | Step 1 for the hidden neuron; `zip` pairs each weight with its input | No hidden score |
| `o1 = sigmoid(z1)` | Step 2 for the hidden neuron | No hidden output |
| `z2 = w4 * o1 + b2` | Step 1 for the output neuron | No output score |
| `o2 = sigmoid(z2)` | Step 2 for the output neuron | No prediction |
| `return z1, o1, z2, o2` | Hands back values needed later | Backpropagation has nothing to use |
| `z1, o1, z2, o2 = forward(...)` | Runs the first forward pass | Nothing is predicted |
| `loss = (y - o2) ** 2` | Squared error | You cannot report the starting error |
| first `print` | Shows the results | Values stay hidden |
| `delta2 = ...` | Gradient of loss with respect to z₂ | No error signal at the output |
| `o2 * (1 - o2)` | Slope of the sigmoid | The gradient would be wrong |
| `delta1 = ...` | Passes the error signal back to the hidden neuron | Earlier weights cannot learn |
| `grad_w4 = delta2 * o1` | Gradient for w₄ | w₄ cannot be updated |
| `grad_b2 = delta2` | Gradient for b₂ (its input is 1) | b₂ cannot be updated |
| `grad_w = [...]` | One gradient per input weight | w₁ to w₃ cannot be updated |
| `grad_b1 = delta1` | Gradient for b₁ | b₁ cannot be updated |
| `w4 -= lr * grad_w4` | Updates w₄ | w₄ stays at its old value |
| `b2 -= lr * grad_b2` | Updates b₂ | b₂ stays at its old value |
| `w = [...]` (update) | Updates the three input weights | They stay unchanged |
| `b1 -= lr * grad_b1` | Updates b₁ | b₁ stays unchanged |
| `new_o2 = forward(...)[3]` | Predicts again; index 3 is the fourth returned value, ŷ | You cannot check for improvement |
| second `print` | Shows the new prediction and loss | The improvement is invisible |

---

## 16. Revision sheet

### Memory hook: **F L B U R**

**F**orward → **L**oss → **B**ackward → **U**pdate → **R**epeat

### Core formulas

$$
z = w^{T}x + b
$$

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

$$
L = (y - \hat{y})^2
$$

$$
J = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

$$
w^{\text{new}} = w^{\text{old}} - \eta \frac{\partial L}{\partial w}
$$

### Key facts

- ANN = multi-layer perceptron = multilayer neural network.
- The input layer is not counted.
- Every hidden and output neuron does: weighted sum, then activation.
- Forward propagation predicts. Backward propagation finds the gradients. The optimizer updates.
- Loss is for one record. Cost is for many.

### Self-test

1. What are the two steps inside a neuron?
2. How many layers does the example network have?
3. Why is w₄ handled before w₁ in backpropagation?
4. What is the difference between backpropagation and an optimizer?
5. If ŷ = 0.8 and y = 1, what is the squared error?

**Answers**

1. Weighted sum plus bias, then activation.
2. Two: one hidden and one output.
3. It is closer to the loss, and the gradients of earlier weights build on the later part of the chain.
4. Backpropagation calculates gradients. The optimizer uses them to update weights.
5. (1 − 0.8)² = 0.04.

### Coming next

- Backward propagation in depth and the weight update formula.
- Types of loss and cost functions.
- Optimizers.
- Activation functions and when to use each.
- Weight initialisation techniques.
