# The Perceptron: Intuition, Working, Advantages and Disadvantages

> **Big idea in one line:** a perceptron multiplies each input by a weight, adds a bias, and passes the result through an activation function to answer a yes/no question.

## Contents

1. What is a perceptron?
2. The running example
3. Architecture
4. Weights
5. Step 1: weighted sum and bias
6. Step 2: activation function
7. A full forward pass by hand
8. Error and weight updates
9. Geometry: the linear classifier
10. Advantages and disadvantages
11. Multi-layer perceptron (ANN)
12. Python code, line by line
13. Revision sheet

> Boxes marked **Added** or **Precision note** go beyond or tighten the lecture wording.

---

## 1. What is a perceptron?

A **perceptron** is the simplest neural network unit.

- It is also called a **single-layer neural network**.
- It solves **binary classification** problems, where the answer is one of two classes: pass/fail, yes/no, 1/0.
- It is the **basic building block** of an Artificial Neural Network (ANN).

**Analogy:** think of a judge with a scorecard. Each piece of evidence gets an importance score. The judge adds everything up and gives one verdict: yes or no.

### Two kinds of perceptron models

- **Single-layer perceptron:** one layer that does computation. This is "the perceptron".
- **Multi-layer perceptron (MLP):** several layers of neurons. It is usually called an ANN or multilayer neural network.

---

## 2. The running example

We want to predict whether a student passes, using two facts about them.

| Student | IQ (x₁) | Study hours (x₂) | Result (y) |
|---|---|---|---|
| 1 | 95 | 3 | Fail (0) |
| 2 | 110 | 4 | Pass (1) |
| 3 | 100 | 5 | Pass (1) |

- **Features (inputs):** IQ and study hours.
- **Output (target):** pass or fail.
- **y** is the real answer. **ŷ** ("y hat") is the model's predicted answer.

---

## 3. Architecture

```mermaid
flowchart LR
    x1["x1 : IQ"] -- "w1" --> S
    x2["x2 : Study hours"] -- "w2" --> S
    one["constant 1"] -- "b" --> S
    subgraph N["One neuron"]
        S["Step 1: weighted sum z"] --> A["Step 2: activation"]
    end
    A --> y["y_hat : 0 or 1"]
```

### The parts

| Part | What it does | What happens without it |
|---|---|---|
| Input layer | Receives the features | The model has no data to judge |
| Weights | Set how much each input matters | All inputs could not be given different importance |
| Bias | Shifts the decision point | The boundary is forced through the origin |
| Summation | Combines everything into one number, z | There is no single score to judge |
| Activation | Turns z into the output | The output is any number, not a class |

### Input layer

- It has **one node per input feature**. We have two features, so two nodes: x₁ and x₂.
- The number of inputs is **not restricted**. With n features you have n input nodes.
- It does no calculation. It only passes values forward.

### The neuron

The neuron does the two processing steps (sections 5 and 6) and gives the output.

### Why "single layer"?

- The input layer is **not counted**, because nothing is computed there.
- Only one computing layer remains, and it holds one neuron.

> **Precision note:** the lecture calls this neuron "hidden layer 1". In standard terminology, a single-layer perceptron has **no hidden layer**: that one neuron is the **output layer**, because its result is directly visible. A "hidden" layer is one that sits between the input and the output. If an exam or interview asks, use the standard meaning.

---

## 4. Weights

Each connection from an input to the neuron has a **weight**: w₁ for x₁, w₂ for x₂.

**A weight says how strongly an input influences the output.**

- Large positive weight: the input pushes strongly towards 1.
- Large negative weight: the input pushes strongly towards 0.
- Weight near zero: the input hardly matters (when inputs are on similar scales).

### The hot-object analogy

- A hot object is placed on your left hand.
- Neurons carry and process the signal, and your brain learns that there is danger.
- You pull away your **left** hand, not your right.
- In network language: the connections relevant to that signal have **high weights**, so the right neurons activate and produce the right response.

### The learning analogy

- A child is not born knowing what a dog or a hen is.
- Parents point and say "this is a dog", again and again.
- After enough examples, the child recognises dogs alone.

A neural network is the same: **training means adjusting the weights** until the network gives correct answers. Weights usually start as random values (or zeros for a simple perceptron).

> **Added:** these analogies give intuition only. Real biological neurons are far more complex than this model.

---

## 5. Step 1: weighted sum and bias

Multiply each input by its weight, then add the results.

### Two inputs

$$
z = w_1x_1 + w_2x_2
$$

### Add the bias

$$
z = w_1x_1 + w_2x_2 + b
$$

### General form with n inputs

$$
z = \sum_{i=1}^{n} w_ix_i + b
$$

### Expanded form

$$
z = w_1x_1 + w_2x_2 + w_3x_3 + \dots + w_nx_n + b
$$

The order does not matter, since wᵢxᵢ equals xᵢwᵢ.

### What is the bias?

The bias **b** is an extra adjustable number. You can picture it as the weight on an extra input that is always 1.

$$
b \times 1 = b
$$

### Why is it needed?

**Reason from the lecture:** suppose all weights are zero.

$$
z = 0 \cdot x_1 + 0 \cdot x_2
$$

$$
z = 0
$$

Every input is wiped out. A non-zero bias lets the neuron still produce a non-zero value.

$$
z = 0 + b
$$

$$
z = b
$$

**The deeper reason (added):** without a bias, an input of all zeros always gives z = 0, and the separating line must pass through the origin. The bias lets the line move to wherever the data needs it.

**Analogy:** weights tilt the line. The bias slides it.

> **Precision note:** the lecture describes bias as "noise" that helps the model generalise. It is better to think of it as a **learned offset (threshold shift)**. It is not random noise.

### Link to linear regression

The bias plays the role of the **intercept**.

Straight line:

$$
y = mx + c
$$

Linear regression:

$$
\hat{y} = \beta_0 + \beta_1x_1 + \beta_2x_2 + \dots + \beta_nx_n
$$

Perceptron, step 1:

$$
z = b + w_1x_1 + w_2x_2 + \dots + w_nx_n
$$

| Regression | Perceptron |
|---|---|
| β₁ … βₙ (coefficients) | w₁ … wₙ (weights) |
| β₀ or c (intercept) | b (bias) |

---

## 6. Step 2: activation function

z can be any number, such as −250 or 3.7. We need a class. The **activation function** transforms z into a useful output.

### A. Step function

$$
\text{step}(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \le 0 \end{cases}
$$

```text
 output
   1 |              ●───────────
     |              ┊
     |              ┊
   0 |──────────────●
     └──────────────┼───────────── z
                    0
```

- Output is **exactly 0 or 1**, nothing in between.
- The **threshold** is z = 0.

### B. Sigmoid function

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

```text
 output
 1.0 |                      ___------
     |                  _--
 0.5 |- - - - - - - - -●
     |             __-
 0.0 |------___----
     └─────────────────┼───────────── z
                       0
```

- Output is any value **between 0 and 1**, never exactly 0 or 1.
- It can be read as "how confident the model is that the class is 1".

To get a class, apply a threshold of 0.5 to the **sigmoid output**:

$$
\hat{y} = \begin{cases} 1 & \text{if } \sigma(z) > 0.5 \\ 0 & \text{if } \sigma(z) \le 0.5 \end{cases}
$$

> **Precision note:** the lecture says "if z is greater than 0.5". The 0.5 threshold applies to **σ(z)**, not to z. Since σ(0) = 0.5, the condition σ(z) > 0.5 is the same as z > 0.

### C. Other activation functions

**Tanh** gives values between −1 and +1:

$$
\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}
$$

**ReLU** keeps positive values and turns negative values into 0. Its range is 0 to infinity:

$$
\text{ReLU}(z) = \max(0, z)
$$

### Comparison

| Function | Output range | Good for | Limitation |
|---|---|---|---|
| Step | 0 or 1 | Classic perceptron | Gives no gradient to learn from with backpropagation |
| Sigmoid | 0 to 1 | Binary output as a probability | Gradient becomes tiny for large positive or negative z |
| Tanh | −1 to 1 | Zero-centred hidden outputs | Same tiny-gradient problem |
| ReLU | 0 to ∞ | Common choice in hidden layers | A neuron can get stuck outputting 0 |

**Without activation:** you have only a raw score. In multi-layer networks it is even worse: stacked layers without non-linear activations collapse into one linear function.

---

## 7. A full forward pass by hand

Going from inputs to output (step 1, then step 2) is called the **forward pass**, or **forward propagation**.

Take student 1: IQ = 95, hours = 3, real answer y = 0. The weights below are chosen only for illustration.

$$
w_1 = 0.01, \quad w_2 = 0.5, \quad b = -1
$$

### Attempt 1

$$
z = (0.01)(95) + (0.5)(3) + (-1)
$$

$$
z = 0.95 + 1.5 - 1
$$

$$
z = 1.45
$$

$$
\hat{y} = \text{step}(1.45) = 1
$$

The real answer is 0, so this is **wrong**.

### Attempt 2: change the bias to −3

$$
z = 0.95 + 1.5 - 3
$$

$$
z = -0.55
$$

$$
\hat{y} = \text{step}(-0.55) = 0
$$

This is **correct**.

### The same two values with sigmoid

$$
\sigma(1.45) \approx 0.81
$$

$$
\sigma(-0.55) \approx 0.37
$$

The first is above 0.5 (class 1). The second is below 0.5 (class 0).

---

## 8. Error and weight updates

### Measuring the error

$$
\text{error} = y - \hat{y}
$$

| y | ŷ | error | Meaning |
|---|---|---|---|
| 0 | 0 | 0 | Correct, keep the weights |
| 1 | 1 | 0 | Correct, keep the weights |
| 1 | 0 | +1 | Score too low, raise it |
| 0 | 1 | −1 | Score too high, lower it |

A zero error on one record does not prove the weights are good. They must work for **all records**.

### The training loop

```mermaid
flowchart LR
    A["Initialise weights"] --> B["Forward pass"]
    B --> C["Compare y_hat with y"]
    C -- "wrong" --> D["Update weights and bias"]
    D --> B
    C -- "all records correct" --> E["Stop"]
```

### Added: the perceptron learning rule

The lecture says the weights are changed and the forward pass is repeated, and calls this inefficient. The classic perceptron does not have to change them blindly. It has a simple rule (Rosenblatt's rule).

Weight update:

$$
w_i^{\text{new}} = w_i^{\text{old}} + \eta \, (y - \hat{y}) \, x_i
$$

Bias update:

$$
b^{\text{new}} = b^{\text{old}} + \eta \, (y - \hat{y})
$$

- **η (eta)** is the **learning rate**: how big each correction is.
- If the prediction is correct, (y − ŷ) = 0 and nothing changes.
- If the data is linearly separable, this rule is guaranteed to find a separating line in a finite number of updates.
- Its limit: it works for this single neuron, but gives no way to train hidden layers. That is what backpropagation solves.

### Loss and cost

- **Loss function:** measures the error for **one record**.
- **Cost function:** combines the error over **all records**, usually as an average.

An example, squared error loss:

$$
L = (y - \hat{y})^2
$$

Cost over m records:

$$
J = \frac{1}{m} \sum_{j=1}^{m} (y_j - \hat{y}_j)^2
$$

---

## 9. Geometry: the linear classifier

The perceptron switches its answer where z = 0.

$$
w_1x_1 + w_2x_2 + b = 0
$$

Solve for x₂ (when w₂ is not zero):

$$
w_2x_2 = -w_1x_1 - b
$$

$$
x_2 = -\frac{w_1}{w_2}x_1 - \frac{b}{w_2}
$$

This is a straight line, called the **decision boundary**.

```text
 x2
  |  ○  ○    \
  |    ○  ○   \
  |  ○         \     ×
  |             \  ×    ×
  |              \    ×   ×
  └───────────────\──────────── x1
        class A    \    class B
```

- Points on one side are class 1, points on the other side are class 0.
- So the perceptron is a **linear classifier**.
- With 2 features the boundary is a line, with 3 a plane, with more a **hyperplane**.

> **Precision note:** the lecture calls this a "best fit line". In classification, the line does not pass through the points as in regression. It **separates** them. The perceptron also stops at *any* separating line, not necessarily the best one.

---

## 10. Advantages and disadvantages

### Advantages

- Solves **linearly separable** binary classification problems.
- Very simple and easy to understand.
- Fast and cheap to compute (added).
- It is the foundation for larger neural networks.

### Disadvantage 1: only linear boundaries

Data is **non-linearly separable** when no single straight line can split the classes.

```text
 x2
  |        ×    ×    ×
  |     ×    ○  ○      ×
  |    ×   ○   ○  ○     ×
  |     ×    ○  ○      ×
  |        ×    ×    ×
  └────────────────────────── x1
```

No straight line can put all ○ on one side and all × on the other.

### The classic example: XOR (added)

XOR outputs 1 only when the two inputs are different.

| x₁ | x₂ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

For a perceptron to solve it, all four conditions must hold:

$$
b \le 0
$$

$$
w_2 + b > 0
$$

$$
w_1 + b > 0
$$

$$
w_1 + w_2 + b \le 0
$$

Add the second and third conditions:

$$
w_1 + w_2 + 2b > 0
$$

Move one b to the right:

$$
w_1 + w_2 + b > -b
$$

Since b ≤ 0, we know −b ≥ 0:

$$
w_1 + w_2 + b > 0
$$

This **contradicts** the fourth condition. So no weights and bias can solve XOR.

### Disadvantage 2: weak training mechanism

- The lecture's model only does the forward steps, then changes weights and tries again.
- This is not efficient.
- It has no backpropagation, no optimizer, and (with a step function) no useful gradient.

### Disadvantage 3: limited problems

- It cannot solve complex problems.
- On its own it handles only two classes.
- On non-separable data, the basic learning rule never settles (added).

---

## 11. Multi-layer perceptron (ANN)

To solve non-linear problems we add **hidden layers**.

```mermaid
flowchart LR
    x1((x1)) --> h1((h1))
    x1 --> h2((h2))
    x2((x2)) --> h1
    x2 --> h2
    h1 --> o((output))
    h2 --> o
```

### How two layers solve XOR (added)

Hidden neuron 1 asks "is at least one input on?":

$$
h_1 = \text{step}(x_1 + x_2 - 0.5)
$$

Hidden neuron 2 asks "are both inputs on?":

$$
h_2 = \text{step}(x_1 + x_2 - 1.5)
$$

The output asks "at least one, but not both?":

$$
\hat{y} = \text{step}(h_1 - h_2 - 0.5)
$$

| x₁ | x₂ | h₁ | h₂ | ŷ |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 | 0 |

These weights were set by hand. Backpropagation is how a network **learns** such weights (using smooth or piecewise activations in place of the step).

### What you will study next

| Topic | Question it answers |
|---|---|
| Forward propagation | How does input become output? |
| Loss functions | How wrong is the output? |
| Backward propagation | How much did each weight contribute to the error? |
| Optimizers | How should each weight be changed? |
| Activation functions | Which one should be used, and when? |

```mermaid
flowchart LR
    A["Forward propagation"] --> B["Loss"]
    B --> C["Backward propagation"]
    C --> D["Optimizer updates weights"]
    D --> A
```

Backpropagation was a major breakthrough because it makes updating weights in many layers efficient. It became widely known through work by Rumelhart, Hinton and Williams in 1986. With these tools we can build **deep** neural networks for complex problems.

### Single-layer vs multi-layer

| Point | Single-layer | Multi-layer |
|---|---|---|
| Hidden layers | None (standard definition) | One or more |
| Boundary | Linear | Can be non-linear |
| Training | Perceptron rule | Backpropagation with an optimizer |
| Cost to run | Low | Higher |
| Easy to interpret | Yes | Less so |

---

## 12. Python code, line by line (added)

This trains a perceptron on our three students using plain Python.

```python
data = [(95, 3, 0), (110, 4, 1), (100, 5, 1)]

def scale(iq, hours):
    return [(iq - 100) / 10, hours - 4]

def step(z):
    return 1 if z > 0 else 0

def predict(x, w, b):
    z = w[0] * x[0] + w[1] * x[1] + b
    return step(z)

w = [0.0, 0.0]
b = 0.0
lr = 1.0

for epoch in range(1, 11):
    mistakes = 0
    for iq, hours, y in data:
        x = scale(iq, hours)
        y_hat = predict(x, w, b)
        error = y - y_hat
        if error != 0:
            w[0] += lr * error * x[0]
            w[1] += lr * error * x[1]
            b += lr * error
            mistakes += 1
    print(f"epoch {epoch}: mistakes={mistakes}, w={w}, b={b}")
    if mistakes == 0:
        break
```

### Explanation

| Code | Why it exists | If removed or changed |
|---|---|---|
| `data = [...]` | Stores (IQ, hours, result) for each student | Nothing to learn from |
| `def scale(...)` | Defines a function that puts both features on a small, similar range | IQ (about 100) would dominate hours (about 4) and learning would be much slower |
| `(iq - 100) / 10` | Centres IQ around 0 and shrinks it | Large values cause large, jumpy updates |
| `hours - 4` | Centres study hours around 0 | The bias has to do more work |
| `def step(z)` | Defines the activation function | Needed by `predict` |
| `return 1 if z > 0 else 0` | Applies the threshold at 0 | Output would not be a class |
| `def predict(x, w, b)` | Groups the forward pass | You would repeat this logic everywhere |
| `z = ...` | Step 1: weighted sum plus bias | No score to judge |
| `return step(z)` | Step 2: activation | The function would return nothing |
| `w = [0.0, 0.0]` | One starting weight per feature | `predict` has no weights |
| `b = 0.0` | Starting bias | `predict` has no bias |
| `lr = 1.0` | Learning rate, the size of each correction | Updates would have no step size |
| `for epoch in range(1, 11)` | An **epoch** is one pass over all data; allow up to 10 | Only one pass, which is not enough here |
| `mistakes = 0` | Resets the error counter each epoch | You could not tell whether this epoch was clean |
| `for iq, hours, y in data` | Visits each student | The model would not see every record |
| `x = scale(iq, hours)` | Prepares the inputs | Raw values would be used |
| `y_hat = predict(...)` | Gets the model's guess | Nothing to compare |
| `error = y - y_hat` | Gives −1, 0 or +1 | No direction for the correction |
| `if error != 0` | Updates only after a mistake | Weights stay the same anyway, but mistakes would be miscounted |
| `w[0] += ...` | Corrects the IQ weight | IQ's influence is never learned |
| `w[1] += ...` | Corrects the hours weight | Study hours' influence is never learned |
| `b += lr * error` | Corrects the bias | The line could not shift |
| `mistakes += 1` | Counts wrong predictions | The loop would think all is correct and stop early |
| `print(...)` | Shows progress | Training still works, but silently |
| `if mistakes == 0: break` | Stops when every record is correct | Wasted epochs |

### Output

```text
epoch 1: mistakes=1, w=[1.0, 0.0], b=1.0
epoch 2: mistakes=1, w=[1.5, 1.0], b=0.0
epoch 3: mistakes=0, w=[1.5, 1.0], b=0.0
```

### Tracing the two updates

Epoch 1, student 2 has scaled inputs (1, 0). The prediction is 0 but the answer is 1, so error = +1:

$$
w = (0, 0) + 1 \cdot (+1) \cdot (1, 0) = (1, 0)
$$

$$
b = 0 + 1 = 1
$$

Epoch 2, student 1 has scaled inputs (−0.5, −1). The prediction is 1 but the answer is 0, so error = −1:

$$
w = (1, 0) + 1 \cdot (-1) \cdot (-0.5, -1) = (1.5, 1)
$$

$$
b = 1 - 1 = 0
$$

### The learned boundary

In scaled values:

$$
1.5 \left( \frac{IQ - 100}{10} \right) + (hours - 4) = 0
$$

In original units:

$$
hours = 19 - 0.15 \times IQ
$$

A student above this line is predicted to pass. For IQ 95 the line is at 4.75 hours, so 3 hours means fail.

> Three rows are only enough to show the mechanics. This is not a reliable model of real students.

---

## 13. Revision sheet

### Memory hook: **I W B S A**

**I**nputs → **W**eights → **B**ias → **S**um → **A**ctivation

### Core formulas

$$
z = \sum_{i=1}^{n} w_ix_i + b
$$

$$
\hat{y} = f(z)
$$

$$
w_i^{\text{new}} = w_i^{\text{old}} + \eta \, (y - \hat{y}) \, x_i
$$

$$
b^{\text{new}} = b^{\text{old}} + \eta \, (y - \hat{y})
$$

### Key facts

- Perceptron = single-layer neural network = **linear binary classifier**.
- The input layer is not counted as a layer.
- Weights = importance. Bias = shift.
- Step output: 0 or 1. Sigmoid output: between 0 and 1.
- Works for linearly separable data only. XOR is the famous failure.
- Non-linear problems need an MLP with non-linear activations.

### Self-test

1. Why is the input layer not counted?
2. What happens to the boundary if there is no bias?
3. Where does the 0.5 threshold apply in sigmoid?
4. Why can a perceptron not solve XOR?
5. What is the difference between loss and cost?

**Answers**

1. It performs no computation.
2. It must pass through the origin.
3. To the sigmoid output σ(z), not to z.
4. No single straight line separates its two classes.
5. Loss is for one record, cost is over all records.
