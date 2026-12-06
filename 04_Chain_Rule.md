# Chain Rule of Derivatives

> **Big idea in one line:** an early weight affects the loss through a series of steps, so **multiply** the slopes along each path, and **add** the results of all paths.

## Contents

1. Why we need the chain rule
2. What the chain rule is
3. Network 1: updating w₄
4. Network 1: updating w₁
5. Assignments: w₂ and w₃
6. Network 2: two hidden layers and two paths
7. Solving the two-path assignment
8. Worked numbers for network 2
9. Python code, line by line
10. Revision sheet

> Boxes marked **Added** or **Correction** go beyond or fix the lecture wording.

---

## 1. Why we need the chain rule

Every weight is updated with the same formula:

$$
w^{\text{new}} = w^{\text{old}} - \eta \frac{\partial L}{\partial w^{\text{old}}}
$$

The only difficult part is the slope:

$$
\frac{\partial L}{\partial w^{\text{old}}}
$$

The loss does not contain w directly. A weight changes a neuron's output, which changes the next neuron's output, and so on until the loss. The **chain rule** lets us calculate the slope through all these steps.

**Analogy:** a row of gears. Turning the first turns the second, which turns the third. To know how much the last gear moves, multiply the effect of each connection.

---

## 2. What the chain rule is

If L depends on O, and O depends on w:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial O} \cdot \frac{\partial O}{\partial w}
$$

### The "cancelling" check

$$
\frac{\partial L}{\cancel{\partial O}} \cdot \frac{\cancel{\partial O}}{\partial w} = \frac{\partial L}{\partial w}
$$

> **Precision note:** derivatives are not really fractions that cancel. This is a **memory trick** for checking that your chain links up. With two or more paths, cancelling alone will not tell you that the paths must be added.

### Simple number example (added)

Suppose:

$$
O = 3w
$$

$$
L = O^2
$$

Then:

$$
\frac{\partial L}{\partial O} = 2O, \quad \frac{\partial O}{\partial w} = 3
$$

At w = 2, we have O = 6:

$$
\frac{\partial L}{\partial w} = (2)(6)(3) = 36
$$

Direct check: L = 9w², so the slope is 18w = 36. ✔

---

## 3. Network 1: updating w₄

### Structure

```mermaid
flowchart LR
    x1["x1"] -- w1 --> O1
    x2["x2"] -- w2 --> O1
    x3["x3"] -- w3 --> O1
    O1["Hidden layer 1<br/>output O1"] -- w4 --> O2["Output layer<br/>output O2"]
    O2 --> L["Loss"]
```

- **Forward propagation:** inputs → O₁ → O₂ → loss.
- **Backward propagation:** loss → back through the network, updating weights.

### The formula

$$
w_4^{\text{new}} = w_4^{\text{old}} - \eta \frac{\partial L}{\partial w_4^{\text{old}}}
$$

### Dependency chain

```text
w4 ──► O2 ──► Loss
```

- The loss depends on O₂.
- O₂ depends on w₄.

### Chain rule

$$
\frac{\partial L}{\partial w_4} = \frac{\partial L}{\partial O_2} \cdot \frac{\partial O_2}{\partial w_4}
$$

The result may be positive or negative. Multiply it by η and subtract it from the old weight.

### Opening up each factor (added)

The neuron does two steps:

$$
z_2 = O_1w_4 + b_2
$$

$$
O_2 = \sigma(z_2)
$$

So, with squared error loss L = (y − O₂)²:

$$
\frac{\partial L}{\partial O_2} = -2(y - O_2)
$$

$$
\frac{\partial O_2}{\partial w_4} = O_2(1 - O_2) \cdot O_1
$$

The term O₂(1 − O₂) is the slope of the sigmoid.

---

## 4. Network 1: updating w₁

### The formula

$$
w_1^{\text{new}} = w_1^{\text{old}} - \eta \frac{\partial L}{\partial w_1^{\text{old}}}
$$

### Dependency chain

```text
w1 ──► O1 ──► O2 ──► Loss
```

- The loss depends on O₂.
- O₂ depends on O₁, because O₁ is multiplied by w₄ and then passed through the activation.
- O₁ depends on w₁.

### Chain rule

$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial O_2} \cdot \frac{\partial O_2}{\partial O_1} \cdot \frac{\partial O_1}{\partial w_1}
$$

> **Correction:** at one point the lecture says "O₂ depends on w₄ and w₄ depends on O₁". A weight does not depend on an output. O₂ depends on **both** w₄ and O₁. For w₁, the path goes through **O₁**, and w₄ appears inside ∂O₂/∂O₁.

### Opening up each factor (added)

$$
\frac{\partial O_2}{\partial O_1} = O_2(1 - O_2) \cdot w_4
$$

$$
\frac{\partial O_1}{\partial w_1} = O_1(1 - O_1) \cdot x_1
$$

---

## 5. Assignments: w₂ and w₃

The lecture leaves these for you. **Try them before reading on.**

### Solution

Only the last factor changes.

$$
\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial O_2} \cdot \frac{\partial O_2}{\partial O_1} \cdot \frac{\partial O_1}{\partial w_2}
$$

$$
w_2^{\text{new}} = w_2^{\text{old}} - \eta \frac{\partial L}{\partial w_2^{\text{old}}}
$$

$$
\frac{\partial L}{\partial w_3} = \frac{\partial L}{\partial O_2} \cdot \frac{\partial O_2}{\partial O_1} \cdot \frac{\partial O_1}{\partial w_3}
$$

$$
w_3^{\text{new}} = w_3^{\text{old}} - \eta \frac{\partial L}{\partial w_3^{\text{old}}}
$$

> **Key insight:** the first two factors are the same for w₁, w₂ and w₃. Backpropagation calculates them **once and reuses them**. This reuse is why it is efficient.

### With numbers (added)

Using the values from the earlier ANN lesson:

$$
x = (95, 4, 4), \quad y = 1, \quad \eta = 1
$$

$$
w_1 = 0.01, \; w_2 = 0.02, \; w_3 = 0.03, \; w_4 = 0.02
$$

$$
b_1 = 0.001, \quad b_2 = 0.03
$$

Forward pass:

$$
O_1 \approx 0.7597, \quad O_2 \approx 0.5113
$$

Shared factors:

$$
\frac{\partial L}{\partial O_2} \approx -0.9774
$$

$$
\frac{\partial O_2}{\partial O_1} \approx 0.004997
$$

Last factors:

$$
\frac{\partial O_1}{\partial w_1} \approx 17.343
$$

$$
\frac{\partial O_1}{\partial w_2} = \frac{\partial O_1}{\partial w_3} \approx 0.7302
$$

Results:

| Weight | Slope | Old value | New value |
|---|---|---|---|
| w₁ | −0.0847 | 0.01 | 0.0947 |
| w₂ | −0.0036 | 0.02 | 0.0236 |
| w₃ | −0.0036 | 0.03 | 0.0336 |

All slopes are negative, so all three weights increase.

---

## 6. Network 2: two hidden layers and two paths

### Structure

| Layer | Neurons | Outputs |
|---|---|---|
| Input layer | Features | x |
| Hidden layer 1 | 1 | O₁₁ |
| Hidden layer 2 | 2 | O₂₁, O₂₂ |
| Output layer | 1 | O₃₁ |

One output neuron means this is a **binary classification** problem.

### Reading the names

**O₂₁** means: output of **layer 2**, **neuron 1**.

```mermaid
flowchart LR
    x["x1"] -- w1 --> O11
    O11 -- w2 --> O21
    O11 -- w3 --> O22
    O21 -- w4 --> O31
    O22 -- w5 --> O31
    O31 --> L["Loss"]
```

Only the weights needed for this derivation are labelled.

> **Correction:** the audio also mentions an "O₁₂". Hidden layer 1 is described as having only one neuron, and both routes start from w₁, so both pass through **O₁₁**. These notes treat "O₁₂" as a slip. The whiteboard is not visible in the transcript, so check it against the video diagram if yours differs.

### The question

How do we update w₁?

$$
w_1^{\text{new}} = w_1^{\text{old}} - \eta \frac{\partial L}{\partial w_1^{\text{old}}}
$$

> **Correction:** the audio says "w₁ old multiplied by learning rate". The correct formula is w₁ old **minus** learning rate times the slope.

---

## 7. Solving the two-path assignment

w₁ reaches the loss by **two routes**:

```text
                 ┌──► O21 ──┐
w1 ──► O11 ──────┤          ├──► O31 ──► Loss
                 └──► O22 ──┘
```

### Path 1 (through O₂₁)

$$
P_1 = \frac{\partial L}{\partial O_{31}} \cdot \frac{\partial O_{31}}{\partial O_{21}} \cdot \frac{\partial O_{21}}{\partial O_{11}} \cdot \frac{\partial O_{11}}{\partial w_1}
$$

### Path 2 (through O₂₂)

$$
P_2 = \frac{\partial L}{\partial O_{31}} \cdot \frac{\partial O_{31}}{\partial O_{22}} \cdot \frac{\partial O_{22}}{\partial O_{11}} \cdot \frac{\partial O_{11}}{\partial w_1}
$$

### Add the paths

$$
\frac{\partial L}{\partial w_1} = P_1 + P_2
$$

### Written in full

$$
\frac{\partial L}{\partial w_1} = \left[ \frac{\partial L}{\partial O_{31}} \cdot \frac{\partial O_{31}}{\partial O_{21}} \cdot \frac{\partial O_{21}}{\partial O_{11}} \cdot \frac{\partial O_{11}}{\partial w_1} \right] + \left[ \frac{\partial L}{\partial O_{31}} \cdot \frac{\partial O_{31}}{\partial O_{22}} \cdot \frac{\partial O_{22}}{\partial O_{11}} \cdot \frac{\partial O_{11}}{\partial w_1} \right]
$$

### The rule to remember

- **Along** a path: **multiply**.
- **Between** paths: **add**.

**Analogy:** two roads carry water from one tap to one tank. Each road has its own series of valves (multiply them). The tank receives the total from both roads (add them).

### Shorter factored form (added)

Both paths share the first and last factors:

$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial O_{31}} \left[ \frac{\partial O_{31}}{\partial O_{21}} \frac{\partial O_{21}}{\partial O_{11}} + \frac{\partial O_{31}}{\partial O_{22}} \frac{\partial O_{22}}{\partial O_{11}} \right] \frac{\partial O_{11}}{\partial w_1}
$$

### What if we dropped one path?

The slope would be incomplete, because part of w₁'s effect on the loss would be ignored.

---

## 8. Worked numbers for network 2 (added)

All values are chosen for illustration.

$$
x = (95, 4, 4), \quad y = 1, \quad \eta = 1
$$

| Neuron | Weights | Bias |
|---|---|---|
| O₁₁ | w₁ = 0.01 (x₁), 0.02 (x₂), 0.03 (x₃) | 0.001 |
| O₂₁ | w₂ = 0.02 | 0.001 |
| O₂₂ | w₃ = 0.01 | 0.001 |
| O₃₁ | w₄ = 0.03, w₅ = 0.02 | 0.03 |

### Forward pass

$$
O_{11} \approx 0.7597
$$

$$
O_{21} \approx 0.5040, \quad O_{22} \approx 0.5021
$$

$$
O_{31} \approx 0.5138
$$

$$
L = (1 - 0.5138)^2 \approx 0.2364
$$

### Factors

| Factor | Formula | Value |
|---|---|---|
| ∂L/∂O₃₁ | −2(y − O₃₁) | −0.9724 |
| ∂O₃₁/∂O₂₁ | O₃₁(1 − O₃₁) w₄ | 0.007494 |
| ∂O₃₁/∂O₂₂ | O₃₁(1 − O₃₁) w₅ | 0.004996 |
| ∂O₂₁/∂O₁₁ | O₂₁(1 − O₂₁) w₂ | 0.005000 |
| ∂O₂₂/∂O₁₁ | O₂₂(1 − O₂₂) w₃ | 0.002500 |
| ∂O₁₁/∂w₁ | O₁₁(1 − O₁₁) x₁ | 17.343 |

### Combine

$$
P_1 \approx -0.000632
$$

$$
P_2 \approx -0.000211
$$

$$
\frac{\partial L}{\partial w_1} = P_1 + P_2 \approx -0.000843
$$

### Update

$$
w_1^{\text{new}} = 0.01 - (1)(-0.000843)
$$

$$
w_1^{\text{new}} \approx 0.010843
$$

### An observation

This slope (−0.00084) is about 100 times smaller than w₁'s slope in network 1 (−0.0847). Here the signal passes through more small factors. When this keeps happening in deep networks, early layers learn very slowly. It is called the **vanishing gradient problem**.

> The two networks use different weights, so this is an illustration and not a controlled comparison. The sigmoid's slope is at most 0.25, which is one cause. Small weights, as chosen here, are another.

---

## 9. Python code, line by line (added)

This calculates the two-path slope and checks it a second way.

```python
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

x1, x2, x3, y = 95, 4, 4, 1
w2, w3, w4, w5 = 0.02, 0.01, 0.03, 0.02

def forward(w1):
    o11 = sigmoid(w1 * x1 + 0.02 * x2 + 0.03 * x3 + 0.001)
    o21 = sigmoid(w2 * o11 + 0.001)
    o22 = sigmoid(w3 * o11 + 0.001)
    o31 = sigmoid(w4 * o21 + w5 * o22 + 0.03)
    return o11, o21, o22, o31

w1 = 0.01
o11, o21, o22, o31 = forward(w1)

dL_do31 = -2 * (y - o31)
do31_do21 = o31 * (1 - o31) * w4
do31_do22 = o31 * (1 - o31) * w5
do21_do11 = o21 * (1 - o21) * w2
do22_do11 = o22 * (1 - o22) * w3
do11_dw1 = o11 * (1 - o11) * x1

path1 = dL_do31 * do31_do21 * do21_do11 * do11_dw1
path2 = dL_do31 * do31_do22 * do22_do11 * do11_dw1
grad = path1 + path2

h = 1e-5
loss_up = (y - forward(w1 + h)[3]) ** 2
loss_down = (y - forward(w1 - h)[3]) ** 2
numeric = (loss_up - loss_down) / (2 * h)

print(f"path1={path1:.8f}")
print(f"path2={path2:.8f}")
print(f"chain rule={grad:.8f}")
print(f"numeric   ={numeric:.8f}")
print(f"new w1={w1 - 1.0 * grad:.8f}")
```

### Explanation

| Code | Why it exists | If removed or changed |
|---|---|---|
| `import math` | Provides the exponential function | `math.exp` fails |
| `def sigmoid(z)` and `return` | The activation function | No neuron outputs |
| `x1, x2, x3, y = ...` | Inputs and true answer | Nothing to compute with |
| `w2, w3, w4, w5 = ...` | Weights held fixed in this test | The layers are not connected |
| `def forward(w1)` | Runs the network for any value of w₁ | The numeric check would be awkward |
| `o11 = ...` | Hidden layer 1 | Later layers have no input |
| `o21 = ...`, `o22 = ...` | The two neurons that create two paths | There would be no branching |
| `o31 = ...` | Output neuron | No prediction |
| `return ...` | Gives back all outputs | Derivatives cannot use them |
| `w1 = 0.01` | The weight being studied | Nothing to update |
| `o11, ... = forward(w1)` | The forward pass | Outputs are unknown |
| `dL_do31` | Slope of loss with respect to the output | Both paths lose their start |
| `do31_do21`, `do31_do22` | Output's sensitivity to each hidden neuron | Paths cannot be traced back |
| `do21_do11`, `do22_do11` | Layer 2's sensitivity to layer 1 | The chain is broken |
| `do11_dw1` | Layer 1's sensitivity to w₁ | The slope would not be about w₁ |
| `path1`, `path2` | Multiply along each route | No path contributions |
| `grad = path1 + path2` | Add the routes | One route would be ignored |
| `h = 1e-5` | A tiny nudge | No numeric check |
| `loss_up`, `loss_down` | Loss just above and below w₁ | Slope cannot be estimated |
| `numeric = ...` | Change in loss divided by change in w₁ | Nothing to verify against |
| `print(...)` | Shows the results | Results stay hidden |

### Output

```text
path1=-0.00063191
path2=-0.00021065
chain rule=-0.00084256
numeric   =-0.00084256
new w1=0.01084256
```

The chain rule result and the numeric estimate **match**, so the derivation is correct. This test is called **gradient checking**.

---

## 10. Revision sheet

### Memory hook: **"Multiply along, add across."**

### Core formulas

$$
w^{\text{new}} = w^{\text{old}} - \eta \frac{\partial L}{\partial w^{\text{old}}}
$$

$$
\frac{\partial L}{\partial w_4} = \frac{\partial L}{\partial O_2} \cdot \frac{\partial O_2}{\partial w_4}
$$

$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial O_2} \cdot \frac{\partial O_2}{\partial O_1} \cdot \frac{\partial O_1}{\partial w_1}
$$

$$
\frac{\partial L}{\partial w} = \sum_{\text{all paths}} \left( \text{product of slopes on the path} \right)
$$

### Method for any weight

1. Draw every route from the weight to the loss.
2. Write one slope for each step of a route.
3. Multiply the slopes on each route.
4. Add the routes.
5. Put the result into the update formula.

### Self-test

1. Why does w₁ need more factors than w₄?
2. When do we add terms?
3. Which factors do w₁, w₂ and w₃ share in network 1?
4. If hidden layer 2 had three neurons, how many paths would w₁ have in network 2?

**Answers**

1. It is further from the loss.
2. When the weight affects the loss through more than one route.
3. ∂L/∂O₂ and ∂O₂/∂O₁.
4. Three.

### Coming next

- Loss functions.
- Activation functions: why not only sigmoid, and their advantages and disadvantages.
- Optimizers.
