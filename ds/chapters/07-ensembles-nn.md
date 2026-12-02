# Chapter 7: Ensembles and neural networks

<!-- contents -->
- [7.1 Bagging, boosting and random forests](#71-bagging-boosting-and-random-forests)
- [7.2 Neural networks and deep learning](#72-neural-networks-and-deep-learning)
- [7.3 Practice](#73-practice)
<!-- /contents -->

## 7.1 Bagging, boosting and random forests

### Many weak opinions, one strong one

A single decision tree (§6.3) has high variance: retrain it on a slightly different sample and it can change completely. Ask a hundred different trees and average their answers, and the wobbles cancel. That is the whole idea of an **ensemble**. There are two ways to build one: grow the members *independently* and average them (bagging, random forests), or grow them *one after another*, each fixing the last one's mistakes (boosting, below in §7.1).

<!-- define: id=bagging official="Bagging" aka="bootstrap aggregating, bootstrap, bootstrap sample, out-of-bag" -->
> **Bagging** · **b**ootstrap **agg**regat**ing**: train each model on a **bootstrap sample** (n points drawn *with replacement* from the n training points) and combine them by voting (classification) or averaging (regression).
>
> **Background.** A bootstrap sample leaves out each point with probability $(1 - 1/n)^n \to e^{-1} \approx 0.368$, so about a third of the data is **out-of-bag** for each model and can test it, a free validation set. Averaging $B$ models with variance $\sigma^2$ and correlation $\rho$ gives variance $\rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$: bagging cuts variance, most when the models disagree (small ρ).
>
> **Example.** 100 bagged trees vote 63 "pass" to 37 "fail": predict pass.
>
> **Not to be confused with.** Boosting, which trains models in sequence on reweighted data (§7.1).
>
> **Used for.** High-variance learners (deep trees); Module 6 and lab 7.

<!-- explore: id=oob title="How much of the data does a bootstrap sample leave out?"
in: n = 10 [1..200 step 1] "training points n"; B = 100 [1..500 step 1] "number of models B"; rho = 0.3 [0..1 step 0.05] "correlation between models ρ"
out: out = (1 - 1/n)^n "P(a point is out-of-bag)" fmt=.4f; varr = rho + (1 - rho)/B "variance of the average, as a fraction of one model's" fmt=.4f
plot: curve (1-1/x)^x x=1..60 mark=n label="(1 − 1/n)ⁿ" cls=blue
plot: hline exp(-1) label="1/e ≈ 0.368"
axis: xlabel="n" ylabel="probability" y=0..0.5
check: out tol=0.001
-->

![How much of the data does a bootstrap sample leave out?](fig/07-ensembles-nn/oob.x.svg)

*Figure: How much of the data does a bootstrap sample leave out?. With training points n = 10, number of models B = 100, correlation between models ρ = 0.3: P(a point is out-of-bag) = 0.3487; variance of the average, as a fraction of one model's = 0.3070.*

<!-- define: id=random-forest official="Random forest" aka="random forests, feature bagging" -->
> **Random forest** · bagging of decision trees with one more source of randomness: at each split a tree may consider only a random subset of the inputs, usually $\sqrt p$ of the $p$ inputs for classification.
>
> **Background.** If one input is very strong, every bagged tree splits on it first and the trees are alike (high ρ); hiding it from some splits forces different trees, lowering ρ and so the variance of the average. Forests also rank **feature importance** by how much each input reduces impurity across all trees.
>
> **Example.** With 16 inputs, each split looks at 4 of them, chosen afresh at every split.
>
> **Not to be confused with.** A single deep tree, which is one high-variance opinion.
>
> **Used for.** Strong default classifiers on tabular data; lab 7.

<!-- define: id=boosting official="Boosting" aka="AdaBoost, gradient boosting, weak learner" -->
> **Boosting** · training **weak learners** (barely better than guessing, such as one-split trees) in sequence, each focusing on the points the previous ones got wrong, and combining them in a weighted vote.
>
> **Background.** **AdaBoost**: give all points weight $1/n$; train a weak learner; compute its weighted error $\varepsilon$ and its **say** $\alpha = \frac12\ln\frac{1 - \varepsilon}{\varepsilon}$; multiply the weights of wrong points by $e^{\alpha}$ and right ones by $e^{-\alpha}$, then normalise; repeat. The final classifier is $\text{sign}\left(\sum_t \alpha_t h_t(x)\right)$. **Gradient boosting** generalises it: each new tree fits the residual errors of the ensemble so far. Boosting cuts *bias*; too many rounds can overfit.
>
> **Example.** A learner with ε = 0.2 gets α = ½ ln 4 = 0.693.
>
> **Not to be confused with.** Bagging, whose members are independent and equally weighted.
>
> **Used for.** The AdaBoost numerical; XGBoost and LightGBM in practice.

<!-- remember: id=ens kind=pairs hook="Parallel Variance, Serial Bias" -->
> **Remember: bagging against boosting** · *Parallel Variance, Serial Bias*
>
> - **Bagging and forests** — models trained in **parallel** on bootstrap samples, averaged; cut **variance**
> - **Boosting** — models trained in **series** on reweighted data, weighted vote; cut **bias**

<!-- formula: id=ada-f explore=ada -->
> **Formula: AdaBoost's say and weight update**
>
> $$\alpha_t = \frac{1}{2}\ln\frac{1 - \varepsilon_t}{\varepsilon_t}, \qquad w_i \leftarrow \frac{w_i\, e^{-\alpha_t y_i h_t(x_i)}}{Z_t}$$
>
> - $\varepsilon_t$: the weighted error of learner $t$; $\alpha_t$: its say in the final vote
> - $y_i, h_t(x_i) \in \{-1, +1\}$: the true and predicted labels; $Z_t$: the sum that makes the weights add to 1
>
> **When.** Each round of AdaBoost.

<!-- explore: id=ada title="AdaBoost: a weak learner's say"
in: eps = 0.2 [0.01..0.99 step 0.01] "weighted error ε"
out: alpha = 0.5*log((1 - eps)/eps) "say α" fmt=.4f; up = exp(alpha) "wrong points' weights × e^α" fmt=.3f; down = exp(-alpha) "right points' weights × e^−α" fmt=.3f
plot: curve 0.5*log((1-x)/x) x=0.01..0.99 mark=eps label="α = ½ ln((1 − ε)/ε)"
plot: hline 0
axis: xlabel="ε" ylabel="α"
check: alpha tol=0.002
-->

![AdaBoost: a weak learner's say](fig/07-ensembles-nn/ada.x.svg)

*Figure: AdaBoost: a weak learner's say. With weighted error ε = 0.2: say α = 0.6931; wrong points' weights × e^α = 2.000; right points' weights × e^−α = 0.500.*

<!-- worked: id=w-ada type=numerical -->
**Worked: one round of AdaBoost.** *Q. Five points with labels 1, 1, −1, −1, 1; a stump predicts 1, 1, 1, −1, 1. With equal starting weights, find ε, α and the new weights.*

**Answer layout.**

```text
Table: y, h, right?, w (1) → ε as the sum of wrong weights (1) → α (1) → multiply and normalise (1) → what changed and why (1).
```

<!-- engine: stats do=adaboost
x, y, h
1, 1, 1
2, 1, 1
3, -1, 1
4, -1, -1
5, 1, 1
-->

<!-- engine-out: engine-85 (made by scripts/us_engine.py; do not edit) -->
| # | y | h(x) | right? | w | w·e^(−αyh) | new w |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | yes | 0.2 | 0.1 | 0.125 |
| 2 | 1 | 1 | yes | 0.2 | 0.1 | 0.125 |
| 3 | -1 | 1 | no | 0.2 | 0.4 | 0.5 |
| 4 | -1 | -1 | yes | 0.2 | 0.1 | 0.125 |
| 5 | 1 | 1 | yes | 0.2 | 0.1 | 0.125 |
| **Σ** |  |  |  | **1** | **0.8** | **1** |

Weighted error ε = Σ w over the wrong points = **0.2**; the classifier's say α = ½ ln((1 − ε)/ε) = ½ ln(0.8/0.2) = **0.6931**. Wrong points are multiplied by e^α = 2, right ones by e^(−α) = 0.5, then all are divided by Z = 0.8, so the next weak learner focuses on the mistakes.
<!-- /engine-out -->

The one wrong point now carries half the total weight (0.5), so the next stump will be pushed hard to classify it correctly.

### In Python (lab assignment 7)

<!-- code: id=ens-py timeout=60 -->
```python
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier
X, y = make_classification(n_samples=400, n_features=10, n_informative=4, random_state=1)
models = {"one tree": DecisionTreeClassifier(random_state=1),
          "bagging": BaggingClassifier(DecisionTreeClassifier(), n_estimators=50, random_state=1),
          "forest": RandomForestClassifier(n_estimators=50, random_state=1),
          "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=1)}
for name, m in models.items():
    print(f"{name:9} 5-fold accuracy {cross_val_score(m, X, y, cv=5).mean():.3f}")
```
```text
one tree  5-fold accuracy 0.782
bagging   5-fold accuracy 0.845
forest    5-fold accuracy 0.847
AdaBoost  5-fold accuracy 0.782
```

### What goes wrong

**Bagging a stable model**: averaging many near-identical linear regressions changes nothing; bagging helps high-variance learners. **Boosting noisy labels**: AdaBoost keeps raising the weight of mislabelled points and chases them; use fewer rounds or a robust loss. **ε ≥ 0.5**: a learner no better than chance gets α ≤ 0 and must be discarded or flipped.

**Check yourself**

<!-- q: idea=bagging type=recall -->
1. Why does a bootstrap sample leave out about 36.8% of the points?

<details>
<summary>Answer</summary>

Each draw misses a given point with probability 1 − 1/n; all n draws miss it with probability (1 − 1/n)ⁿ, which tends to e⁻¹ ≈ 0.368.

</details>

<!-- q: idea=boosting type=apply mirrors=w-ada -->
2. A weak learner has weighted error 0.1. Find its say α and the factor applied to the weights of the points it got wrong.

<details>
<summary>Answer</summary>

α = ½ ln(0.9/0.1) = ½ ln 9 = **1.0986**; wrong points are multiplied by e^α = **3** (before normalising).

</details>

<!-- q: idea=random-forest type=explain wrong="a random forest is bagging with nothing added" -->
3. What does a random forest add to bagged trees, and why does it help?

<details>
<summary>Answer</summary>

A random subset of inputs at each split. It makes the trees less alike (lower correlation ρ), so averaging them cancels more variance.

</details>

## 7.2 Neural networks and deep learning

### A neuron is logistic regression

Take logistic regression (§6.2): multiply inputs by weights, add a bias, pass through a sigmoid. That *is* an artificial neuron. A neural network wires many of them in layers, so that the outputs of one layer are the inputs of the next, and learns all the weights together.

<!-- define: id=neural-network official="Neural network" aka="artificial neural network, neuron, perceptron, activation function, ReLU, layer, hidden layer, deep learning" -->
> **Neural network** · a model made of layers of **neurons**; each neuron computes $a = g(w \cdot x + b)$, a weighted sum of its inputs passed through a non-linear **activation** $g$.
>
> **Background.** Activations: sigmoid $\frac{1}{1 + e^{-z}}$, tanh, and **ReLU** $\max(0, z)$, the default in deep networks. Without a non-linear $g$, any number of layers collapses into one linear model. A network with at least one **hidden layer** can approximate any continuous function (the universal approximation theorem). **Deep learning** uses many layers: **CNNs** share weights across an image to detect local patterns; **RNNs** and **transformers** handle sequences. The **perceptron** (Rosenblatt, 1958) is a single neuron with a step activation.
>
> **Example.** Inputs (hours 0.5, attendance 0.8), weights (2, 1), bias −1: z = 1 + 0.8 − 1 = 0.8; with a sigmoid, a = 0.69.
>
> **Not to be confused with.** The brain: the name is a loose analogy; the maths is chained logistic regressions.
>
> **Used for.** Module 6; images, speech, text.

<!-- define: id=backpropagation official="Backpropagation" aka="backprop, vanishing gradient" -->
> **Backpropagation** · computing the gradient of the loss with respect to every weight in a network by the chain rule (§1.2), working backwards from the output; gradient descent then updates each weight by $w \leftarrow w - \eta \frac{\partial L}{\partial w}$.
>
> **Background.** For one sigmoid neuron with squared loss $L = \frac12(a - y)^2$: $\frac{\partial L}{\partial w_j} = (a - y)\,a(1 - a)\,x_j$, the product of three local derivatives (loss to output, output to sum, sum to weight). In a deep net the same products chain through every layer; when many factors are small (sigmoid slopes are at most 0.25), the gradient **vanishes** in early layers, which is one reason ReLU replaced the sigmoid.
>
> **Example.** Below: one step for one neuron.
>
> **Not to be confused with.** Gradient descent itself: backpropagation *computes* the gradient; gradient descent *uses* it.
>
> **Used for.** Training every network; the backpropagation numerical.

<!-- steps: id=derive-backprop kind=derive title="The gradient of one neuron, by the chain rule"
start: L = ½(a − y)²,  a = σ(z),  z = w·x + b
---
do: differentiate the loss by the output
show: ∂L/∂a = a − y ; mark: a − y
say: The power rule on ½(a − y)²: the ½ cancels the 2.
---
do: differentiate the output by the sum
show: ∂a/∂z = a(1 − a) ; mark: a(1 − a)
say: The sigmoid's derivative, as in logistic regression.
---
do: differentiate the sum by a weight
show: ∂z/∂wⱼ = xⱼ,  ∂z/∂b = 1 ; mark: xⱼ
say: z is linear in the weights.
---
do: chain them
show: ∂L/∂wⱼ = (a − y)·a(1 − a)·xⱼ ; mark: (a − y)·a(1 − a)·xⱼ
say: Multiply the local derivatives along the path from the loss back to the weight. That is all backpropagation does, layer after layer.
-->
![Animation in 4 steps: The gradient of one neuron, by the chain rule. It starts with differentiate the loss by the output and ends with chain them: Multiply the local derivatives along the path from the loss back to the weight. That is all backpropagation does, layer after layer.](fig/07-ensembles-nn/derive-backprop.gif)

<!-- explore: id=neuron title="One neuron, one step of backpropagation"
in: x1 = 0.5 [0..1 step 0.05] "input x₁"; x2 = 0.8 [0..1 step 0.05] "input x₂"; w1 = 2 [-3..3 step 0.1] "weight w₁"; w2 = 1 [-3..3 step 0.1] "weight w₂"; b = -1 [-3..3 step 0.1] "bias b"; y = 1 [0..1 step 1] "target y"; eta = 0.5 [0.01..2 step 0.01] "learning rate η"
let: z = w1*x1 + w2*x2 + b; a = sigmoid(z); d = (a - y)*a*(1 - a)
out: a "output a" fmt=.4f; L = 0.5*(a - y)^2 "loss" fmt=.5f; g1 = d*x1 "∂L/∂w₁" fmt=.5f; nw1 = w1 - eta*d*x1 "new w₁" fmt=.4f; nb = b - eta*d "new b" fmt=.4f
plot: curve sigmoid(x) x=-6..6 mark=z label="σ(z)"
axis: xlabel="z" ylabel="a"
check: a tol=0.001; g1 tol=0.0005
-->

![One neuron, one step of backpropagation](fig/07-ensembles-nn/neuron.x.svg)

*Figure: One neuron, one step of backpropagation. With input x₁ = 0.5, input x₂ = 0.8, weight w₁ = 2, weight w₂ = 1, bias b = -1, target y = 1, learning rate η = 0.5: output a = 0.6900; loss = 0.04806; ∂L/∂w₁ = -0.03316; new w₁ = 2.0166; new b = -0.9668.*

<!-- formula: id=bp-f explore=neuron -->
> **Formula: the gradient of one sigmoid neuron (squared loss)**
>
> $$\frac{\partial L}{\partial w_j} = (a - y)\, a(1 - a)\, x_j$$
>
> - $a$: the neuron's output; $y$: the target
> - $a(1 - a)$: the sigmoid's slope; $x_j$: the input on that weight
>
> **When.** One step of backpropagation by hand.

<!-- worked: id=w-bp type=numerical -->
**Worked: one step of backpropagation.** *Q. A sigmoid neuron has inputs (0.5, 0.8), weights (2, 1), bias −1 and target 1. With η = 0.5 and squared loss, compute the output, the loss, the gradients and the updated weights.*

**Answer layout.**

```text
Forward: z, a, L (2) → backward: the three local derivatives and their product (2) → update each weight (1).
```

Forward: z = 2×0.5 + 1×0.8 − 1 = 0.8; a = σ(0.8) = <span data-x="neuron.a">0.6900</span>; L = <span data-x="neuron.L">0.04806</span>. Backward: δ = (a − y)a(1 − a) = (0.6900 − 1)(0.6900)(0.3100) = −0.0663; ∂L/∂w₁ = δ × 0.5 = <span data-x="neuron.g1">-0.03316</span>. Update: w₁ = 2 − 0.5 × (−0.0332) = <span data-x="neuron.nw1">2.0166</span>; b = −1 − 0.5 × (−0.0663) = <span data-x="neuron.nb">-0.9668</span>. The output was too low, so every weight on a positive input rises.

<!-- remember: id=nn-train kind=sequence hook="Feed, Lose, Backtrack, Update" -->
> **Remember: one training step of a network** · *Feed, Lose, Backtrack, Update*
>
> 1. **F**eed forward: compute every layer's output
> 2. **L**oss: compare the output with the target
> 3. **B**ackpropagate: chain rule from the loss to every weight
> 4. **U**pdate: w ← w − η·∂L/∂w, then repeat on the next batch

### From one neuron to a deep network

A layer is many neurons side by side, so it is a matrix product: $a^{(l)} = g(W^{(l)} a^{(l-1)} + b^{(l)})$ (§1.3). A network with 2 inputs, a hidden layer of 3 neurons and 1 output has $2\times3 + 3 = 9$ weights and biases in the first layer and $3 + 1 = 4$ in the second: 13 parameters. Backpropagation for the hidden layer reuses the output's error: each hidden neuron's error is the output error, passed back through the weight that connects them, times its own activation slope, $\delta^{(l)} = (W^{(l+1)})^{\top}\delta^{(l+1)} \odot g'(z^{(l)})$. That is why it runs *backwards*: every layer's gradient needs the next layer's error first.

| Network type | Built for | Key idea |
|---|---|---|
| Multilayer perceptron (MLP) | tables of numbers | fully connected layers |
| Convolutional network (CNN) | images | small filters slid across the image, shared weights, pooling |
| Recurrent network (RNN, LSTM) | sequences | a hidden state carried from step to step |
| Transformer | text, and now almost everything | attention: every position weighs every other |

For classification with more than two classes, the output layer uses **softmax**, $p_k = e^{z_k}/\sum_j e^{z_j}$, with the cross-entropy loss; for two classes it reduces to the sigmoid and log-loss of logistic regression.

### What goes wrong

**A learning rate too large** makes the loss jump and diverge; too small, and training crawls. **All weights started at zero**: every neuron in a layer gets the same gradient and stays identical; start with small random weights. **Overfitting**: networks are very flexible (§6.1); use more data, dropout, weight decay (Ridge for networks) and early stopping on a validation set.

**Check yourself**

<!-- q: idea=neural-network type=apply mirrors=w-bp -->
1. A ReLU neuron has weights (1, −2), bias 0.5 and inputs (3, 1). Find its output.

<details>
<summary>Answer</summary>

z = 3 − 2 + 0.5 = 1.5; ReLU(1.5) = **1.5**.

</details>

<!-- q: idea=backpropagation type=explain wrong="backpropagation updates the weights" -->
2. What does backpropagation compute, and what uses its result?

<details>
<summary>Answer</summary>

The gradient of the loss with respect to every weight, by the chain rule from the output backwards. Gradient descent uses it to update the weights.

</details>

<!-- q: idea=neural-network type=explain wrong="more layers without activations make a model more powerful" -->
3. Why must a network's activations be non-linear?

<details>
<summary>Answer</summary>

A composition of linear maps is linear: without a non-linear activation, any number of layers equals a single linear model.

</details>

## 7.3 Practice

<!-- q: idea=backpropagation type=build mirrors=w-bp -->
**Task 1 (build).** Derive ∂L/∂wⱼ for a sigmoid neuron with squared loss, then do one step by hand for inputs (1, 0), weights (0.5, 0.5), bias 0, target 0, η = 1.

<!-- checklist: id=bp -->
- [ ] ∂L/∂a = a − y, ∂a/∂z = a(1 − a), ∂z/∂wⱼ = xⱼ, chained.
- [ ] Forward: z = 0.5, a = σ(0.5) = 0.6225.
- [ ] δ = (0.6225 − 0)(0.6225)(0.3775) = 0.1463.
- [ ] w₁ = 0.5 − 0.1463 = 0.3537; w₂ unchanged (x₂ = 0); b = −0.1463.

<details>
<summary>Answer</summary>

As in the checklist: the neuron overshot the target 0, so the weight on the active input and the bias both fall.

</details>

<!-- q: idea=boosting type=apply mirrors=w-ada -->
**Task 2.** In the first round of AdaBoost on 10 points, a stump misclassifies 3. Find ε, α, the new weight of a misclassified point and of a correct one.

<details>
<summary>Answer</summary>

ε = 0.3; α = ½ ln(0.7/0.3) = 0.4236. Unnormalised: wrong 0.1 × e^0.4236 = 0.1528, right 0.1 × e^−0.4236 = 0.0655. Z = 3(0.1528) + 7(0.0655) = 0.9165. New: wrong **0.1667**, right **0.0714** (the wrong ones now hold half the weight).

</details>

<!-- q: idea=random-forest type=apply unseen="credit-model" mirrors=w-ada -->
**Task 3 (unseen).** A bank's single decision tree for credit risk scores 99% on training data and 71% on new applicants; one feature, salary, dominates every split. (a) Diagnose the problem. (b) Choose between bagging, a random forest and AdaBoost, and justify. (c) How will you measure the improvement without a new test set?

<details>
<summary>Answer</summary>

(a) Overfitting: high variance (§6.1). (b) A random forest: bagging cuts variance, and random feature subsets stop salary from making every tree alike. AdaBoost mainly cuts bias and could overfit further. (c) The out-of-bag error, or k-fold cross-validation.

</details>

<!-- q: idea=neural-network type=apply mirrors=w-bp -->
**Task (code).** Write a Python program that repeats the neuron's gradient step of the worked example 50 times and prints the output and the loss before and after.

<details>
<summary>Answer</summary>

<!-- code: id=ch7-neuron check="python3 ch7-neuron.py" -->
```python
import math
x, w, b, y, eta = [0.5, 0.8], [2.0, 1.0], -1.0, 1.0, 0.5
sig = lambda z: 1 / (1 + math.exp(-z))
def forward():
    a = sig(w[0] * x[0] + w[1] * x[1] + b)
    return a, 0.5 * (a - y) ** 2
print("before: a = %.4f, loss = %.5f" % forward())
for _ in range(50):
    a, _ = forward()
    d = (a - y) * a * (1 - a)
    w = [wj - eta * d * xj for wj, xj in zip(w, x)]
    b -= eta * d
print("after 50 steps: a = %.4f, loss = %.5f" % forward())
```
```text
before: a = 0.6900, loss = 0.04806
after 50 steps: a = 0.8856, loss = 0.00655
```

</details>
