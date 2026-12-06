# Backpropagation and the Weight Update Formula

> **Big idea in one line:** find the slope of the loss with respect to each weight, then move that weight a small step in the **opposite** direction of the slope.

## Contents

1. Network used in this lecture
2. Independent and dependent features
3. How many output neurons?
4. Forward propagation as matrix multiplication
5. Loss functions
6. The weight update formula
7. Gradient descent and the global minimum
8. Why the formula works: slope signs
9. The learning rate
10. When do updates stop?
11. A worked update for w₇ and w₈
12. Python code, line by line
13. Revision sheet

> Boxes marked **Added** or **Correction** go beyond or fix the lecture wording.

---

## 1. Network used in this lecture

```mermaid
flowchart LR
    x1["x1 : IQ"] -- w1 --> h1
    x1 -- w2 --> h2
    x2["x2 : Study hours"] -- w3 --> h1
    x2 -- w4 --> h2
    x3["x3 : Play hours"] -- w5 --> h1
    x3 -- w6 --> h2
    h1["Hidden neuron 1<br/>bias b1"] -- w7 --> o
    h2["Hidden neuron 2<br/>bias b2"] -- w8 --> o
    o["Output neuron<br/>bias b3"] --> y["y_hat"] --> L["Loss"]
```

| Layer | Size |
|---|---|
| Input layer | 3 inputs |
| Hidden layer | 2 neurons |
| Output layer | 1 neuron |

- It is a **two-layer neural network** (the input layer is not counted).
- It is **fully connected**: every input connects to every hidden neuron.
- **w₁ to w₆** go from input to hidden. **w₇ and w₈** go from hidden to output.
- A network can have any number of hidden layers and neurons.
- Compared with the previous lecture, there are now **two** hidden neurons instead of one.

---

## 2. Independent and dependent features

| Type | Meaning | Here |
|---|---|---|
| Independent features | The inputs we are given | x₁ IQ, x₂ study hours, x₃ play hours |
| Dependent feature | The value that depends on the inputs | y: pass (1) or fail (0) |

**Analogy:** ingredients are independent choices. The taste of the dish depends on them.

---

## 3. How many output neurons?

The number depends on the **type of problem**.

| Problem | Output neurons | Typical activation |
|---|---|---|
| Binary classification (pass/fail) | 1 | Sigmoid |
| Multi-class with K classes | K | Softmax |
| Regression, one number (added) | 1 | None (linear) |

- Here the answer is 0 or 1, so **one** neuron is enough.
- With three classes, the usual design has **three** neurons, one per class. The target looks like [1, 0, 0], [0, 1, 0] or [0, 0, 1]. This is called **one-hot encoding**.

> **Correction:** the lecture says "2 or 3" neurons for three classes. The standard choice is 3.

> **Precision note:** a sigmoid output is a number between 0 and 1, such as 0.51. It becomes class 0 or 1 only after applying a threshold.

---

## 4. Forward propagation as matrix multiplication

Each neuron still does: multiply, add bias, activate.

### Hidden neuron 1

$$
z_1 = x_1w_1 + x_2w_3 + x_3w_5 + b_1
$$

### Hidden neuron 2

$$
z_2 = x_1w_2 + x_2w_4 + x_3w_6 + b_2
$$

### Both together

$$
\begin{bmatrix} z_1 & z_2 \end{bmatrix} = \begin{bmatrix} x_1 & x_2 & x_3 \end{bmatrix} \begin{bmatrix} w_1 & w_2 \\ w_3 & w_4 \\ w_5 & w_6 \end{bmatrix} + \begin{bmatrix} b_1 & b_2 \end{bmatrix}
$$

### Shapes

$$
(1 \times 3) \cdot (3 \times 2) = (1 \times 2)
$$

- The **weight matrix** is 3 × 2: three inputs by two hidden neurons.
- The **result** is 1 × 2: one value per hidden neuron.

> **Correction:** 3 × 2 is the shape of the weight matrix, not of the final result. Also, the network has three **inputs** and two hidden **neurons**, not "three input layers and two hidden layers".

### Why use matrices?

One matrix operation replaces many separate multiplications, and computers (especially GPUs) do it very fast.

### Then

$$
O_1 = \sigma(z_1), \quad O_2 = \sigma(z_2)
$$

$$
z_3 = O_1w_7 + O_2w_8 + b_3
$$

$$
\hat{y} = \sigma(z_3)
$$

---

## 5. Loss functions

The **loss** measures the difference between the real output y and the predicted output ŷ. **Our main aim is to reduce it.** A large loss means the weights need updating.

### The simple form used here

$$
L = (y - \hat{y})^2
$$

### Which loss for which problem?

| Regression | Classification |
|---|---|
| Mean Squared Error (MSE) | Binary Cross-Entropy |
| Mean Absolute Error (MAE) | Categorical Cross-Entropy |
| Huber Loss | |

The lecture names these and covers them in depth later. Their formulas are **added** here for reference.

### Mean Squared Error

$$
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

Punishes large errors strongly.

### Mean Absolute Error

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|
$$

Less affected by outliers.

### Huber loss (for one record, with error e = y − ŷ)

$$
L_{\delta} = \begin{cases} \frac{1}{2}e^2 & \text{if } |e| \le \delta \\ \delta\left(|e| - \frac{1}{2}\delta\right) & \text{if } |e| > \delta \end{cases}
$$

Behaves like MSE for small errors and like MAE for large ones. δ is a value you choose.

### Binary cross-entropy

$$
L = -\left[y\log(\hat{y}) + (1-y)\log(1-\hat{y})\right]
$$

For two classes.

### Categorical cross-entropy

$$
L = -\sum_{k=1}^{K} y_k \log(\hat{y}_k)
$$

For more than two classes.

> This lesson uses squared error because it is easy to follow. For a real binary classifier, binary cross-entropy is the usual choice.

---

## 6. The weight update formula

**Backward propagation** starts at the loss and moves backwards. The first weights it reaches are **w₇ and w₈**.

### For w₇

$$
w_{7}^{\text{new}} = w_{7}^{\text{old}} - \eta \frac{\partial L}{\partial w_{7}^{\text{old}}}
$$

### For w₈

$$
w_{8}^{\text{new}} = w_{8}^{\text{old}} - \eta \frac{\partial L}{\partial w_{8}^{\text{old}}}
$$

### General form

$$
w^{\text{new}} = w^{\text{old}} - \eta \frac{\partial L}{\partial w^{\text{old}}}
$$

### Bias, same idea (added)

$$
b^{\text{new}} = b^{\text{old}} - \eta \frac{\partial L}{\partial b^{\text{old}}}
$$

### Each part

| Part | Meaning | If removed |
|---|---|---|
| w_old | Current weight | You lose everything learned so far |
| η (eta) | Learning rate: scales the step | The step size equals the raw slope, which may be far too big or small |
| ∂L/∂w | Slope of the loss with respect to this weight | You do not know which way to move |
| Minus sign | Move against the slope | The loss would **increase** |

### What is a derivative here?

It answers: **"If I nudge this weight a tiny bit, how much does the loss change?"**

$$
\text{slope} = \frac{\text{change in loss}}{\text{change in weight}}
$$

The ratio is taken for a very small change. Geometrically, it is the slope of the **tangent line** to the curve at the current point.

---

## 7. Gradient descent and the global minimum

Plot the loss (vertical) against one weight (horizontal).

```text
 Loss
  |  \                           /
  |   \                         /
  |    ● A                   B ●
  |     \                     /
  |      \                   /
  |       `.               .'
  |          `-._______.-'
  |                ▲
  |         global minimum
  └──────────────────────────────── w
```

- The lowest point of the whole curve is the **global minimum**.
- Training tries to bring the weight there.
- At that point the slope is **exactly zero**.

**Analogy:** you are on a hill in thick fog and want the valley floor. You cannot see it, but you can feel which way the ground slopes under your feet. Take a step downhill, feel again, repeat.

### Optimizer

- An **optimizer** is the method that updates the weights.
- **Its role: reduce the loss value**, which it can only do by changing weights (and biases).
- The simplest one is the **gradient descent optimizer**.
- There are many others, studied later.

> **Precision note:** the curve in the picture is the **loss curve**. **Gradient descent** is the method of walking down it.

### Local minima (the lecture returns to this later)

```text
 Loss
  | \              _
  |  \            / \           /
  |   \    __    /   \         /
  |    \__/  \  /     \       /
  |     ▲     \/       \_____/
  |   local                ▲
  |  minimum         lower minimum
  └──────────────────────────────── w
```

> **Added:** the smooth bowl is a simplified picture. Real neural network loss surfaces have many dimensions, with local minima, flat regions and **saddle points**. The slope is zero at these too, so zero slope alone does not prove we are at the global minimum.

---

## 8. Why the formula works: slope signs

**Reading a tangent line:** look at its right-hand end.

- Right end points **down**: slope is **negative**.
- Right end points **up**: slope is **positive**.

### Case 1: negative slope (point A, left of the minimum)

```text
  Loss
   |  \
   |   ● A       slope < 0
   |    \
   |     `-.___.-
   |          ▲ minimum
   └──────────────── w
       ──► increase w
```

As w increases, the loss decreases.

$$
\frac{\partial L}{\partial w} < 0
$$

$$
w^{\text{new}} = w^{\text{old}} - \eta \cdot (\text{negative number})
$$

$$
w^{\text{new}} = w^{\text{old}} + \eta \cdot (\text{positive number})
$$

$$
w^{\text{new}} > w^{\text{old}}
$$

The weight **increases**, moving towards the minimum. ✔

### Case 2: positive slope (point B, right of the minimum)

```text
  Loss
   |            /
   |           ● B    slope > 0
   |          /
   |  -.___.-'
   |     ▲ minimum
   └──────────────── w
       decrease w ◄──
```

$$
\frac{\partial L}{\partial w} > 0
$$

$$
w^{\text{new}} = w^{\text{old}} - \eta \cdot (\text{positive number})
$$

$$
w^{\text{new}} < w^{\text{old}}
$$

The weight **decreases**, moving towards the minimum. ✔

### Summary

| Slope | Weight change | Direction |
|---|---|---|
| Negative | Increases | Towards the minimum |
| Positive | Decreases | Towards the minimum |
| Zero | No change | Stays |

> **Correction:** the lecture describes a negative slope as weight and loss being "inversely proportional". It only means that, **at this point**, the loss goes down when the weight goes up. It is not true proportionality.

### A tiny numeric example (added)

Take a simple loss whose minimum is at w = 3:

$$
L = (w-3)^2
$$

$$
\frac{dL}{dw} = 2(w-3)
$$

Start left of the minimum at w = 1, with η = 0.1:

$$
\text{slope} = 2(1-3) = -4
$$

$$
w^{\text{new}} = 1 - (0.1)(-4) = 1.4
$$

Start right of the minimum at w = 5:

$$
\text{slope} = 2(5-3) = 4
$$

$$
w^{\text{new}} = 5 - (0.1)(4) = 4.6
$$

Both moved towards 3.

---

## 9. The learning rate

The **learning rate η** decides the **step size** towards the minimum, and so how fast training converges. **Converge** means settle at a minimum.

Training is iterative: forward, backward, update, forward again, and so on.

### Small learning rate (for example 0.001)

- Takes small, safe steps.
- Usually good practice.
- **Added:** if it is too small, training becomes very slow.

### Large learning rate

- Takes big jumps and bounces from side to side.
- May overshoot and move further and further away.
- **May never converge.**

```text
   Small η                      Too large η
 \              /            \  ●─────────────● /
  ●            /              \  ╲           ╱ /
   ●          /                \    ╲     ╱   /
    ●        /                  \      ╳     /
     ●●.__.-'                    `.__╱   ╲_.'
  steady descent               jumps across, may diverge
```

### Experiment (added)

Same loss L = (w − 3)², starting at w = 0. The goal is w = 3.

| η | Weight after steps 0 to 5 | Behaviour |
|---|---|---|
| 0.001 | 0, 0.006, 0.012, 0.018, 0.024, 0.030 | Far too slow |
| 0.1 | 0, 0.6, 1.08, 1.46, 1.77, 2.02 | Steady approach |
| 0.5 | 0, 3, 3, 3, 3, 3 | Reaches it in one step |
| 1.0 | 0, 6, 0, 6, 0, 6 | Bounces forever |
| 1.1 | 0, 6.6, −1.32, 8.18, −3.22, 10.47 | Diverges |

> These particular values apply only to this simple curve. A good η depends on the problem. 0.001 is a very common, sensible starting value with optimizers such as Adam, even though it is slow in this toy case.

---

## 10. When do updates stop?

At a minimum the slope is zero.

$$
\frac{\partial L}{\partial w} = 0
$$

$$
w^{\text{new}} = w^{\text{old}} - \eta \cdot 0
$$

$$
w^{\text{new}} = w^{\text{old}}
$$

**When w reaches the global minimum, w_new = w_old.** No further change is needed, and the loss is at its lowest value.

> **Added:**
> - The lowest loss is not necessarily zero.
> - In practice the slope rarely becomes exactly zero. We stop when the loss stops improving or after a set number of epochs.
> - Steps naturally shrink near a smooth minimum, because the slope gets smaller.

---

## 11. A worked update for w₇ and w₈ (added)

The lecture gives the formula without numbers. Here is one full example. All starting values are chosen for illustration.

### Setup

$$
x = (95, 4, 4), \quad y = 1, \quad \eta = 1
$$

| w₁ | w₂ | w₃ | w₄ | w₅ | w₆ | w₇ | w₈ | b₁ | b₂ | b₃ |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.02 | 0.03 | 0.01 | 0.02 | 0.03 | 0.02 | 0.01 | 0.001 | 0.001 | 0.03 |

η = 1 is used only to make the change easy to see.

### Forward pass

$$
z_1 = (95)(0.01) + (4)(0.03) + (4)(0.02) + 0.001 = 1.151
$$

$$
z_2 = (95)(0.02) + (4)(0.01) + (4)(0.03) + 0.001 = 2.061
$$

$$
O_1 = \sigma(1.151) \approx 0.7597
$$

$$
O_2 = \sigma(2.061) \approx 0.8871
$$

$$
z_3 = (0.7597)(0.02) + (0.8871)(0.01) + 0.03 \approx 0.0541
$$

$$
\hat{y} = \sigma(0.0541) \approx 0.5135
$$

$$
L = (1 - 0.5135)^2 \approx 0.2367
$$

### Slopes for w₇ and w₈

The path is: weight → z₃ → ŷ → L.

$$
\frac{\partial L}{\partial w_7} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z_3} \cdot \frac{\partial z_3}{\partial w_7}
$$

$$
\frac{\partial L}{\partial \hat{y}} = -2(y - \hat{y}) \approx -0.9730
$$

$$
\frac{\partial \hat{y}}{\partial z_3} = \hat{y}(1-\hat{y}) \approx 0.2498
$$

$$
\frac{\partial z_3}{\partial w_7} = O_1 \approx 0.7597
$$

$$
\frac{\partial L}{\partial w_7} = (-0.9730)(0.2498)(0.7597) \approx -0.1847
$$

$$
\frac{\partial L}{\partial w_8} = (-0.9730)(0.2498)(0.8871) \approx -0.2156
$$

### Update

Both slopes are negative, so both weights should **increase**.

$$
w_7^{\text{new}} = 0.02 - (1)(-0.1847) = 0.2047
$$

$$
w_8^{\text{new}} = 0.01 - (1)(-0.2156) = 0.2256
$$

### Check

Updating only w₇ and w₈:

| | Before | After |
|---|---|---|
| ŷ | 0.5135 | 0.5952 |
| Loss | 0.2367 | 0.1638 |

The loss went down. ✔

### What about w₁ to w₆?

They affect the loss **indirectly**, through the hidden neurons and then through w₇ or w₈. For example, w₁ follows this path:

```text
w1 ──► z1 ──► O1 ──(w7)──► z3 ──► y_hat ──► Loss
```

So the slope for w₁ depends on w₇, and the slope for w₂ depends on w₈. Calculating this needs the **chain rule of derivatives**, which is the next lecture.

---

## 12. Python code, line by line (added)

This runs gradient descent on the toy loss, so you can test different learning rates.

```python
def loss(w):
    return (w - 3) ** 2

def slope(w):
    return 2 * (w - 3)

for lr in [0.001, 0.1, 0.5, 1.0, 1.1]:
    w = 0.0
    for step in range(5):
        w = w - lr * slope(w)
    print(f"lr={lr}: w={w:.3f}, loss={loss(w):.3f}")
```

| Code | Why it exists | If removed or changed |
|---|---|---|
| `def loss(w)` | Defines what we want to minimise | We could not measure progress |
| `return (w - 3) ** 2` | Bowl-shaped curve with its minimum at 3 | The function returns nothing |
| `def slope(w)` | Defines the derivative function | No direction to move in |
| `return 2 * (w - 3)` | Derivative of the loss | A wrong slope sends w the wrong way |
| `for lr in [...]` | Tries several learning rates | Only one case could be tested |
| `w = 0.0` | Same starting point for every rate | Runs would not be comparable, and the first would fail |
| `for step in range(5)` | Repeats the update five times | Only one update would happen |
| `w = w - lr * slope(w)` | The weight update formula | Nothing is learned |
| Changing `-` to `+` | Would walk uphill | The loss grows |
| `print(...)` | Shows the final weight and loss | Results stay hidden |

### Output

```text
lr=0.001: w=0.030, loss=8.822
lr=0.1: w=2.017, loss=0.966
lr=0.5: w=3.000, loss=0.000
lr=1.0: w=6.000, loss=9.000
lr=1.1: w=10.465, loss=55.726
```

---

## 13. Revision sheet

### Memory hook: **"Go against the slope."**

- Slope negative → go right (increase w).
- Slope positive → go left (decrease w).
- Slope zero → stay.

### Core formulas

$$
w^{\text{new}} = w^{\text{old}} - \eta \frac{\partial L}{\partial w^{\text{old}}}
$$

$$
L = (y - \hat{y})^2
$$

$$
Z = XW + b
$$

### Key facts

- Backpropagation updates the weights nearest the output first (w₇, w₈).
- The optimizer's role is to reduce the loss.
- The learning rate sets the step size.
- Too small is slow. Too large may never converge.
- At a minimum, the slope is zero and w stops changing.

### Self-test

1. Why is there a minus sign in the update formula?
2. The slope is +5 and η = 0.1. How does w change?
3. What happens with a very large learning rate?
4. How many output neurons suit a 4-class problem?
5. Why do w₁ to w₆ need the chain rule?

**Answers**

1. To move opposite to the slope, which lowers the loss.
2. It decreases by 0.5.
3. It overshoots, oscillates or diverges.
4. Four, usually with softmax.
5. They affect the loss only through later layers.

### Coming next

- **Chain rule of derivatives** for w₁ to w₆.
- Loss functions in depth.
- Other optimizers.
