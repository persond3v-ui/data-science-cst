# Chapter 6: Classification and model validation

<!-- contents -->
- [6.1 Bias, variance and validation](#61-bias-variance-and-validation)
- [6.2 Logistic regression, LDA and QDA](#62-logistic-regression-lda-and-qda)
- [6.3 Trees and support vector machines](#63-trees-and-support-vector-machines)
- [6.4 Practice](#64-practice)
<!-- /contents -->

## 6.1 Bias, variance and validation

### Why a perfect training score is a warning

Fit a curve that passes through every one of the class of eight's points ([[ex:class8]]) and its training error is zero. Ask it about a ninth student and it may predict nonsense: it learned the noise of those eight students along with the pattern. Every method in this chapter has a dial between *too simple* and *too flexible*, and setting the dial well is most of the craft of machine learning.

<!-- define: id=bias-variance official="Bias-variance trade-off" aka="bias, overfitting, underfitting, bias-variance decomposition" -->
> **Bias-variance trade-off** · the expected prediction error on new data splits into **bias²** (error from a model too simple to capture the pattern), **variance** (error from a model so flexible it changes with every training sample) and **irreducible noise** σ²; making a model more flexible lowers bias and raises variance.
>
> **Background.** For squared error, $E[(y - \hat f(x))^2] = \text{Bias}[\hat f(x)]^2 + \text{Var}[\hat f(x)] + \sigma^2$. A model with high bias **underfits** (high training and test error); one with high variance **overfits** (low training error, high test error). The best flexibility minimises the sum, not either part.
>
> **Example.** A straight line through curved data has high bias; a degree-7 polynomial through eight points has high variance; kNN with k = 1 is very flexible, with k = n it predicts the mean everywhere.
>
> **Not to be confused with.** Variance of the data (§2.1): here *variance* is how much the fitted model would change if trained on another sample.
>
> **Used for.** Choosing k, λ, tree depth or network size; the Module 5 question "explain the bias-variance trade-off".

Move the complexity slider. The numbers come from a simple illustrative model of the three parts (bias² falling as 1/complexity, variance rising with it), not from a real data set, but the shape is the one every real method shows.

<!-- explore: id=bv title="Bias², variance and test error as the model grows more flexible"
in: d = 4 [1..15 step 1] "model complexity (degree, or 1/k)"; b = 20 [1..50 step 1] "bias scale"; v = 0.6 [0.1..3 step 0.1] "variance scale"; s2 = 2 [0..10 step 0.5] "noise σ²"
let: bias2 = b/d; var = v*d
out: bias2 "bias²" fmt=.2f; var "variance" fmt=.2f; test = bias2 + var + s2 "expected test error" fmt=.2f; best = sqrt(b/v) "complexity with least test error" fmt=.2f
plot: curve b/x x=1..15 label="bias²" cls=blue
plot: curve v*x x=1..15 label="variance" cls=red
plot: curve b/x+v*x+s2 x=1..15 label="test error" cls=k
plot: vline d
axis: xlabel="complexity" ylabel="error" y=0..30
check: test tol=0.05
-->

![Bias², variance and test error as the model grows more flexible](fig/06-classification/bv.x.svg)

*Figure: Bias², variance and test error as the model grows more flexible. With model complexity (degree, or 1/k) = 4, bias scale = 20, variance scale = 0.6, noise σ² = 2: bias² = 5.00; variance = 2.40; expected test error = 9.40; complexity with least test error = 5.77.*

<!-- remember: id=bv-signs kind=pairs hook="Both High, Train Low" -->
> **Remember: how to tell which problem you have** · *Both High, Train Low*
>
> - **Underfitting (high bias)** — training and test error **both high**: make the model more flexible
> - **Overfitting (high variance)** — **training error low**, test error high: simplify, regularise or get more data

### The trade-off in methods you know

Every method in this book has a flexibility dial, and the trade-off reads the same on each. **kNN**: k = 1 copies the nearest training point, so its prediction jumps whenever one training point changes (low bias, high variance); k = n predicts the overall average for everyone (high bias, zero variance). **Ridge and Lasso**: λ = 0 is plain least squares; a large λ shrinks the model towards predicting the mean. **Trees**: a deep tree has one leaf per training point; a stump asks a single question. **Polynomials**: degree 1 is a line; degree n − 1 passes through every point. More data helps in every case: variance shrinks as the sample grows, so a bigger training set lets you afford a more flexible model. That is why deep networks, which are enormously flexible, need enormous data sets (chapter 7).

### Measuring test error honestly: validation

You cannot judge a model on the data it was fitted to. Validation keeps some data back.

<!-- define: id=cross-validation official="Cross-validation" aka="k-fold cross-validation, holdout, validation set, LOOCV, leave-one-out" -->
> **Cross-validation** · estimating a model's error on new data by fitting it on part of the data and testing it on the rest, repeated so every point is tested once.
>
> **Background.** **Holdout**: one train/test split (simple, but the estimate depends on the split). **k-fold**: split into k folds; train on k − 1, test on the remaining one, k times; average the k errors. **Leave-one-out (LOOCV)**: k = n. k = 5 or 10 is the usual compromise. Choose λ, k or depth by the cross-validated error, then report the error on a separate **test set** never used for choosing.
>
> **Example.** 5-fold errors 4.1, 3.8, 4.5, 3.9, 4.2 give a CV estimate of 4.1.
>
> **Not to be confused with.** The test set: cross-validation chooses the model; the test set grades the final choice once.
>
> **Used for.** Lab 6; choosing every tuning parameter in this book.

<!-- formula: id=cv-f explore=cv -->
> **Formula: k-fold cross-validation error**
>
> $$\text{CV}_{(k)} = \frac{1}{k}\sum_{j=1}^{k} \text{Err}_j$$
>
> - $k$: the number of folds; $\text{Err}_j$: the error on fold $j$ when the model is trained on the others
>
> **When.** Estimating the error on new data and choosing tuning parameters.

<!-- explore: id=cv title="Cross-validation: average the fold errors"
in: e = [4.1, 3.8, 4.5, 3.9, 4.2] "error on each fold"
out: cv = mean(e) "CV estimate" fmt=.3f; spread = sd(e) "sd across folds" fmt=.3f
plot: bar e
axis: xlabel="fold" ylabel="error"
check: cv tol=0.005
-->

![Cross-validation: average the fold errors](fig/06-classification/cv.x.svg)

*Figure: Cross-validation: average the fold errors. CV estimate = 4.100; sd across folds = 0.274.*

<!-- worked: id=w-bv type=explain -->
**Worked: a 5-mark theory answer.** *Q. Explain the bias-variance trade-off and how cross-validation helps manage it.*

**Answer layout.**

```text
Decomposition formula with each term named (1) → bias and variance in words, with under/overfitting (1)
→ a sketch: bias² falling, variance rising, their sum a U (1) → k-fold CV in three steps (1) → choose the minimum CV error (1).
```

The explore above is the sketch: draw its three curves and mark the bottom of the U.

### What goes wrong

**Tuning on the test set** turns it into a training set: the reported error becomes optimistic. **Data leakage**: standardising with the mean of the whole data, or selecting features before splitting, lets information from the test fold into training; do every preparation step inside the training folds. **Random splits of time-ordered data**: tomorrow's data cannot train a model for today; validate forward in time.

**Check yourself**

<!-- q: idea=bias-variance type=decide mirrors=w-bv wrong="low training error means a good model" -->
1. A model has training error 1% and test error 25%. Which problem is it, and give two remedies.

<details>
<summary>Answer</summary>

Overfitting (high variance). Remedies: regularise (Ridge, Lasso, pruning), reduce flexibility (larger k in kNN, shallower tree), or get more training data.

</details>

<!-- q: idea=cross-validation type=recall -->
2. Describe 5-fold cross-validation in three steps.

<details>
<summary>Answer</summary>

Split the data into 5 folds; for each fold, train on the other 4 and measure the error on it; average the 5 errors.

</details>

## 6.2 Logistic regression, LDA and QDA

### Predicting a yes or a no

Will a student pass? A straight line predicts numbers like 1.3 or −0.2, which are not probabilities. **Logistic regression** (§6.2, defined just below) passes the line through the S-shaped **sigmoid**, which squeezes any number into (0, 1).

<!-- define: id=logistic-regression official="Logistic regression" aka="logistic, sigmoid, log-odds, logit, log-loss, gradient descent" symbol="σ(z)" -->
> **Logistic regression** · a model of a yes/no outcome: $P(y = 1 \mid x) = \sigma(\beta_0 + \beta_1 x)$, where $\sigma(z) = \frac{1}{1 + e^{-z}}$.
>
> **Background.** Equivalently the **log-odds** are linear: $\ln\frac{p}{1 - p} = \beta_0 + \beta_1 x$, so $e^{\beta_1}$ is the **odds ratio** for one unit more of $x$. The coefficients maximise the likelihood, which is the same as minimising the **log-loss** $J = -\frac1n\sum [y\ln p + (1 - y)\ln(1 - p)]$. There is no closed form: **gradient descent** repeats $\beta \leftarrow \beta - \eta\,\nabla J$, with $\frac{\partial J}{\partial \beta_j} = \frac1n\sum (p_i - y_i)x_{ij}$. Predict "yes" when $p \ge 0.5$ (or another threshold).
>
> **Example.** With $\beta_0 = -4$, $\beta_1 = 1$, a student studying 5 hours has $p = \sigma(1) = 0.731$.
>
> **Not to be confused with.** Linear regression on 0/1 labels, which predicts values outside [0, 1].
>
> **Used for.** Lab 6; every binary classifier question.

<!-- explore: id=logit title="Logistic regression: the probability of passing"
in: b0 = -4 [-10..10 step 0.5] "β₀"; b1 = 1 [-3..3 step 0.1] "β₁"; x0 = 5 [0..10 step 0.5] "hours x"
let: z = b0 + b1*x0
out: z "z = β₀ + β₁x" fmt=.3f; p = sigmoid(z) "P(pass | x)" fmt=.4f; odds = exp(b1) "odds ratio per hour" fmt=.3f; x50 = -b0/b1 "x where p = 0.5" fmt=.2f
plot: curve sigmoid(b0+b1*x) x=0..10 mark=x0 label="σ(β₀ + β₁x)"
plot: hline 0.5
axis: xlabel="hours per week" ylabel="P(pass)" y=0..1
check: p tol=0.002
-->

![Logistic regression: the probability of passing](fig/06-classification/logit.x.svg)

*Figure: Logistic regression: the probability of passing. With β₀ = -4, β₁ = 1, hours x = 5: z = β₀ + β₁x = 1.000; P(pass | x) = 0.7311; odds ratio per hour = 2.718; x where p = 0.5 = 4.00.*

<!-- steps: id=derive-logit kind=derive title="The gradient of the log-loss"
start: J = −[y ln p + (1 − y) ln(1 − p)],  p = σ(z),  z = β·x
---
do: differentiate the sigmoid
show: dp/dz = σ(z)(1 − σ(z)) = p(1 − p) ; mark: p(1 − p)
say: The sigmoid's derivative is itself times one minus itself; that is what makes the algebra collapse.
---
do: differentiate J with respect to p
show: dJ/dp = −y/p + (1 − y)/(1 − p) ; mark: dJ/dp
say: The derivative of ln p is 1/p; of ln(1 − p) it is −1/(1 − p).
---
do: chain rule through z
show: dJ/dz = (−y/p + (1 − y)/(1 − p)) · p(1 − p) = p − y ; mark: p − y
say: Multiply out: −y(1 − p) + (1 − y)p = p − y. The error, and nothing else.
---
do: chain rule through β
show: ∂J/∂βⱼ = (p − y)·xⱼ ; mark: (p − y)·xⱼ
say: z = Σβⱼxⱼ, so ∂z/∂βⱼ = xⱼ. Average over the data for the full gradient.
-->
![Animation in 4 steps: The gradient of the log-loss. It starts with differentiate the sigmoid and ends with chain rule through β: z = Σβⱼxⱼ, so ∂z/∂βⱼ = xⱼ. Average over the data for the full gradient.](fig/06-classification/derive-logit.gif)

<!-- worked: id=w-logit type=numerical -->
**Worked: one step of gradient descent.** *Q. Data (hours, pass): (1, 0), (2, 0), (3, 1), (4, 1). Starting from β = (0, 0) with learning rate 0.1, compute the predictions, the log-loss, the gradient and the updated weights.*

**Answer layout.**

```text
Table of x, y, z, p, p − y (2) → log-loss (1) → gradient (1/n)Σ(p − y)x for each weight (1) → update β ← β − η∇J (1).
```

<!-- engine: stats do=logistic-step w=0,0 lr=0.1
hours, pass
1, 0
2, 0
3, 1
4, 1
-->

<!-- engine-out: engine-166 (made by scripts/us_engine.py; do not edit) -->
Weights w = (0, 0) for (1, hours); learning rate η = 0.1.

| hours | pass | z = w·x | p = σ(z) | p − y |
|---|---|---|---|---|
| 1 | 0 | 0 | 0.5 | 0.5 |
| 2 | 0 | 0 | 0.5 | 0.5 |
| 3 | 1 | 0 | 0.5 | -0.5 |
| 4 | 1 | 0 | 0.5 | -0.5 |

Log-loss J = −(1/n)Σ[y ln p + (1 − y) ln(1 − p)] = **0.6931**.

Gradient ∂J/∂wⱼ = (1/n)Σ(p − y)xⱼ = (0, -0.5).

**Update** w ← w − η∇J = (0, 0.05).
<!-- /engine-out -->

### Measuring a classifier: the confusion matrix

<!-- define: id=confusion-matrix official="Confusion matrix" aka="precision, recall, F1, accuracy, specificity, ROC, AUC, TP, FP, FN, TN" -->
> **Confusion matrix** · the 2×2 table of true positives (TP), false positives (FP), false negatives (FN) and true negatives (TN), from which every classification metric is computed.
>
> **Background.** Accuracy = (TP + TN)/N; **precision** = TP/(TP + FP), how many predicted positives are right; **recall** (sensitivity) = TP/(TP + FN), how many real positives are found; specificity = TN/(TN + FP); **F1** = 2PR/(P + R). Moving the threshold trades precision for recall; the **ROC curve** plots recall against 1 − specificity for every threshold, and the area under it (**AUC**) summarises it.
>
> **Example.** Below.
>
> **Not to be confused with.** Accuracy alone, which misleads on imbalanced data: predicting "no fraud" for every transaction is 99% accurate when 1% are fraud.
>
> **Used for.** Every classifier's evaluation in lab 6.

<!-- worked: id=w-conf type=numerical -->
**Worked: metrics from a confusion matrix.** *Q. A pass/fail predictor on 100 students: TP 40, FP 10, FN 5, TN 45. Find accuracy, precision, recall, specificity and F1.*

**Answer layout.**

```text
The 2×2 table labelled (1) → each metric: formula, numbers, value (3) → one line on which matters here (1).
```

<!-- engine: stats do=confusion tp=40 fp=10 fn=5 tn=45 -->

<!-- engine-out: engine-199 (made by scripts/us_engine.py; do not edit) -->
|  | Predicted positive | Predicted negative |
|---|---|---|
| Actual positive | TP = 40 | FN = 5 |
| Actual negative | FP = 10 | TN = 45 |

- Accuracy = (TP + TN)/N = (40 + 45)/100 = **0.85**
- Precision = TP/(TP + FP) = 40/50 = **0.8**
- Recall (sensitivity) = TP/(TP + FN) = 40/45 = **0.8889**
- Specificity = TN/(TN + FP) = 45/55 = **0.8182**
- F1 = 2PR/(P + R) = 2 × 0.8 × 0.8889 / (0.8 + 0.8889) = **0.8421**
<!-- /engine-out -->

### LDA and QDA: classifying with distributions

<!-- define: id=lda official="Linear discriminant analysis (LDA)" aka="LDA, QDA, quadratic discriminant analysis, discriminant" -->
> **Linear discriminant analysis (LDA)** · a classifier that models each class as a normal distribution with its own mean and a **shared** variance, then assigns a point to the class with the highest posterior probability by Bayes' rule (§1.3).
>
> **Background.** With one input, two classes with means $\mu_0, \mu_1$, common variance $\sigma^2$ and priors $\pi_0, \pi_1$, the boundary is the point $x^* = \frac{\mu_0 + \mu_1}{2} + \frac{\sigma^2}{\mu_1 - \mu_0}\ln\frac{\pi_0}{\pi_1}$: with equal priors, the midpoint of the means. Shared variances make the boundary linear. **QDA** lets each class keep its own variance, which bends the boundary into a quadratic: more flexible, more variance (§6.1).
>
> **Example.** Fail marks ~ N(40, 10²), pass ~ N(65, 10²), equal priors: boundary 52.5.
>
> **Not to be confused with.** Logistic regression, which models P(y | x) directly; LDA models P(x | y) and uses Bayes.
>
> **Used for.** Module 5; small data with roughly normal classes.

<!-- explore: id=lda1 title="LDA in one dimension: where the two classes meet"
in: m0 = 40 [0..100 step 1] "mean of class 0"; m1 = 65 [0..100 step 1] "mean of class 1"; s = 10 [2..30 step 0.5] "shared sd σ"; p0 = 0.5 [0.05..0.95 step 0.05] "prior of class 0"
out: xstar = (m0 + m1)/2 + s^2/(m1 - m0)*log(p0/(1 - p0)) "decision boundary x*" fmt=.3f
plot: curve p0*normal_pdf(x,m0,s) x=0..100 label="π₀·N(μ₀, σ²)" cls=blue
plot: curve (1-p0)*normal_pdf(x,m1,s) x=0..100 label="π₁·N(μ₁, σ²)" cls=red
plot: vline xstar label="x*"
axis: xlabel="x" ylabel="prior × density"
check: xstar tol=0.01
-->

![LDA in one dimension: where the two classes meet](fig/06-classification/lda1.x.svg)

*Figure: LDA in one dimension: where the two classes meet. With mean of class 0 = 40, mean of class 1 = 65, shared sd σ = 10, prior of class 0 = 0.5: decision boundary x* = 52.500.*

<!-- remember: id=classifiers kind=pairs hook="Directly, Distributions, Distributions Bent" -->
> **Remember: three probabilistic classifiers** · *Directly, Distributions, Distributions Bent*
>
> - **Logistic regression** — models P(y | x) directly with a sigmoid of a line
> - **LDA** — models each class's distribution, shared variance: a straight boundary
> - **QDA** — each class its own variance: the boundary bends into a curve

### What goes wrong

**Reading β₁ of a logistic model as "probability per unit"**: it is the change in *log-odds*; $e^{\beta_1}$ is the odds ratio. **A threshold of 0.5 by habit**: when missing a positive is costly (disease, fraud), lower it and accept more false positives. **Perfectly separable data** make logistic coefficients grow without limit; regularise.

**Check yourself**

<!-- q: idea=logistic-regression type=apply mirrors=w-logit -->
1. A logistic model has β₀ = −3, β₁ = 0.5. Find P(y = 1) at x = 8 and the x where the probability is 0.5.

<details>
<summary>Answer</summary>

z = −3 + 4 = 1, p = σ(1) = **0.731**. p = 0.5 when z = 0: x = 3/0.5 = **6**.

</details>

<!-- q: idea=confusion-matrix type=apply mirrors=w-conf -->
2. A fraud detector finds 30 of 50 frauds and flags 70 genuine transactions out of 9,950. Find precision and recall.

<details>
<summary>Answer</summary>

TP = 30, FN = 20, FP = 70. Precision = 30/100 = **0.3**; recall = 30/50 = **0.6**.

</details>

<!-- q: idea=lda type=explain wrong="LDA and QDA give the same boundary" -->
3. Why is the LDA boundary a straight line and QDA's a curve?

<details>
<summary>Answer</summary>

LDA assumes one shared variance, so the quadratic terms of the two normal log-densities cancel and the boundary is linear; QDA's separate variances leave the quadratic terms in.

</details>

## 6.3 Trees and support vector machines

### Decision trees: questions in a row

A decision tree classifies by asking one question at a time ("hours > 5?", "attendance > 75%?"), each answer leading to the next question until a leaf gives the class. Learning a tree means choosing, at each node, the question that leaves the children as **pure** as possible.

<!-- define: id=decision-tree official="Decision tree" aka="decision trees, entropy, Gini index, information gain, ID3, CART, pruning" -->
> **Decision tree** · a classifier (or regressor) that splits the data by one attribute at a time, choosing at each node the split with the largest **information gain**, the drop in **impurity** from parent to children.
>
> **Background.** **Entropy** $H(S) = -\sum p_c \log_2 p_c$ (0 for a pure node, 1 for a 50:50 two-class node); **Gini** $= 1 - \sum p_c^2$. Gain $= H(S) - \sum_v \frac{|S_v|}{|S|} H(S_v)$. ID3 uses entropy, CART uses Gini. A tree grown until every leaf is pure overfits; **pruning** cuts back branches that do not improve validation error.
>
> **Example.** Below: outlook gives the largest gain at the root.
>
> **Not to be confused with.** A random forest (chapter 7), which averages many trees.
>
> **Used for.** The tree-splitting numericals; lab 6.

<!-- formula: id=entropy-f explore=impurity -->
> **Formula: entropy and information gain**
>
> $$H(S) = -\sum_c p_c \log_2 p_c, \qquad \text{Gain}(S, A) = H(S) - \sum_{v} \frac{|S_v|}{|S|} H(S_v)$$
>
> - $p_c$: the fraction of class $c$ in node $S$
> - $S_v$: the subset with value $v$ of attribute $A$
>
> **When.** Choosing the split at a node of a decision tree.

<!-- explore: id=impurity title="Impurity of a two-class node"
in: a = 9 [0..20 step 1] "count of class 1"; b = 5 [0..20 step 1] "count of class 2"
out: H = entropy([a, b]) "entropy (bits)" fmt=.4f; G = gini([a, b]) "Gini" fmt=.4f
plot: curve -(x*log2(x)+(1-x)*log2(1-x)) x=0.001..0.999 mark=a/(a+b) label="entropy" cls=blue
plot: curve 2*x*(1-x) x=0..1 label="Gini" cls=red
axis: xlabel="fraction of class 1" ylabel="impurity" y=0..1.05
check: H tol=0.002
-->

![Impurity of a two-class node](fig/06-classification/impurity.x.svg)

*Figure: Impurity of a two-class node. With count of class 1 = 9, count of class 2 = 5: entropy (bits) = 0.9403; Gini = 0.4592.*

<!-- worked: id=w-tree type=numerical -->
**Worked: choosing the root split.** *Q. Six days: (outlook, windy, play): sunny/no/no, sunny/yes/no, overcast/no/yes, rain/no/yes, rain/yes/no, overcast/yes/yes. Which attribute should the root split on?*

**Answer layout.**

```text
Root entropy (1) → for each attribute: counts per value, entropy per value, weighted entropy (2) → gains (1) → the choice (1).
```

<!-- engine: stats do=tree-split steps=tree-gain
outlook, windy, play
sunny, no, no
sunny, yes, no
overcast, no, yes
rain, no, yes
rain, yes, no
overcast, yes, yes
-->

<!-- engine-out: tree-gain (made by scripts/us_engine.py; do not edit) -->
Root: class counts no 3, yes 3. H(S) = −(3/6)log₂(3/6) − (3/6)log₂(3/6) = **1**

| Attribute | Each value: class counts (no/yes) → H | Weighted H | Gain |
|---|---|---|---|
| outlook | overcast: 0/2 → 0; rain: 1/1 → 1; sunny: 2/0 → 0 | 0.3333 | 0.6667 |
| windy | no: 1/2 → 0.918; yes: 2/1 → 0.918 | 0.9183 | 0.0817 |

**Split on outlook**: the largest gain, 0.6667. Information gain = H(S) − Σ (|Sᵥ|/|S|) H(Sᵥ).

![Animation in 4 steps: Impurity left after each split. It starts with Weighted for outlook and ends with Gain for windy: windy: how much impurity the split removes.](fig/06-classification/tree-gain.gif)
<!-- /engine-out -->

### Support vector machines: the widest street

<!-- define: id=svm official="Support vector machine (SVM)" aka="SVM, margin, support vectors, hinge loss, kernel trick, kernel, RBF kernel, soft margin" -->
> **Support vector machine (SVM)** · a classifier that separates two classes with the hyperplane $w \cdot x + b = 0$ that leaves the widest **margin**, $\frac{2}{\lVert w \rVert}$, between them.
>
> **Background.** The points on the margin are the **support vectors**; only they decide the boundary. Maximising the margin is minimising $\frac12\lVert w\rVert^2$ subject to $y_i(w \cdot x_i + b) \ge 1$. A **soft margin** allows violations at a cost $C$ (large C: few violations, narrow margin; small C: wide margin, more errors), which is minimising the **hinge loss** $\max(0, 1 - y_i(w\cdot x_i + b))$ plus $\frac{1}{2}\lVert w\rVert^2$. The **kernel trick** replaces dot products by a kernel $K(x, x')$, such as polynomial $(x\cdot x' + 1)^d$ or **RBF** $e^{-\gamma\lVert x - x'\rVert^2}$, to draw curved boundaries without computing the high-dimensional features.
>
> **Example.** With $w = (1, 1)$, $b = -6$: the boundary is $x_1 + x_2 = 6$ and the margin is $2/\sqrt 2 = 1.414$.
>
> **Not to be confused with.** Logistic regression: both draw a linear boundary, but the SVM depends only on the support vectors and gives no probability.
>
> **Used for.** Module 5 theory; high-dimensional data such as text.

<!-- explore: id=svm title="An SVM boundary and its margin"
in: w1 = 1 [-3..3 step 0.1] "w₁"; w2 = 1 [-3..3 step 0.1] "w₂"; b = -6 [-15..15 step 0.5] "b"
out: margin = 2/sqrt(w1^2 + w2^2) "margin width 2/‖w‖" fmt=.3f; side = w1*2 + w2*2 + b "w·x + b at the point (2, 2)" fmt=.2f
plot: region w1*x+w2*y+b x=0..8 y=0..8
plot: curve -(w1*x+b)/w2 x=0..8 label="w·x + b = 0" cls=k
plot: curve -(w1*x+b-1)/w2 x=0..8 cls=dash
plot: curve -(w1*x+b+1)/w2 x=0..8 cls=dash
plot: scatter [1, 2, 2, 1.5] [1, 2, 1, 3] label="class −1"
plot: points2 [5, 6, 5.5, 7] [4, 5, 6, 3] label="class +1"
axis: xlabel="x₁" ylabel="x₂" x=0..8 y=0..8
check: margin tol=0.005
-->

![An SVM boundary and its margin](fig/06-classification/svm.x.svg)

*Figure: An SVM boundary and its margin. With w₁ = 1, w₂ = 1, b = -6: margin width 2/‖w‖ = 1.414; w·x + b at the point (2, 2) = -2.00.*

<!-- remember: id=svm-parts kind=list hook="Wide Streets Have Kind Corners" -->
> **Remember: the five ideas of an SVM** · *Wide Streets Have Kind Corners*
>
> 1. **W**idest margin 2/‖w‖ between the classes
> 2. **S**upport vectors: the only points that fix the boundary
> 3. **H**inge loss with a soft margin when classes overlap
> 4. **K**ernel trick for curved boundaries (polynomial, RBF)
> 5. **C**: the cost of a violation, trading margin width for errors

### Trees against SVMs, and when to use each

| Point | Decision tree | SVM |
|---|---|---|
| Boundary | axis-parallel steps | a hyperplane, or a curve with a kernel |
| Interpretable? | yes: read the questions down the tree | hardly, beyond the support vectors |
| Inputs | mixed categories and numbers, no scaling | numbers, scaled |
| Weakness | high variance: a small change in data can change the whole tree | choosing the kernel and C; slow on very large data |
| Fix | many trees averaged: random forests (§7.1) | cross-validate C and γ |

A tree is the model to show a bank manager; an SVM is the model to classify text with ten thousand word features. Both are binary at heart: for more than two classes, an SVM trains one-against-one or one-against-rest classifiers and votes, while a tree simply has more labels at its leaves.

### What goes wrong

**Growing a tree to purity**: it memorises the training set. **Information gain favours attributes with many values** (a student ID splits every node perfectly and predicts nothing); C4.5's gain ratio corrects for it. **Unscaled inputs in an SVM**: the margin is a distance, so scale matters as much as in kNN.

**Check yourself**

<!-- q: idea=decision-tree type=apply mirrors=w-tree -->
1. A node has 8 yes and 8 no. A split gives children (6 yes, 2 no) and (2 yes, 6 no). Find the information gain.

<details>
<summary>Answer</summary>

H(parent) = 1. Each child: H(0.75, 0.25) = 0.8113. Weighted: 0.8113. Gain = 1 − 0.8113 = **0.1887**.

</details>

<!-- q: idea=svm type=recall -->
2. What are support vectors, and what is the margin of the hyperplane with w = (3, 4)?

<details>
<summary>Answer</summary>

The training points that lie on the margin and alone determine the boundary. Margin = 2/‖w‖ = 2/5 = **0.4**.

</details>

<!-- q: idea=svm type=explain wrong="the kernel trick computes the high-dimensional features" -->
3. What does the kernel trick avoid computing?

<details>
<summary>Answer</summary>

The mapping of every point into the high-dimensional feature space: the SVM needs only dot products, and the kernel gives those directly from the original inputs.

</details>

## 6.4 Practice

<!-- q: idea=logistic-regression type=build mirrors=w-logit -->
**Task 1 (build).** Derive the gradient of the log-loss for logistic regression, ∂J/∂βⱼ = (p − y)xⱼ, naming the rule at each step, then do one gradient step by hand on the data of the worked example with β = (0, 0) and η = 0.5.

<!-- checklist: id=logit-derive -->
- [ ] σ'(z) = σ(z)(1 − σ(z)) is stated.
- [ ] dJ/dp is correct for both terms.
- [ ] The chain rule gives dJ/dz = p − y.
- [ ] ∂z/∂βⱼ = xⱼ gives the gradient, averaged over the data.
- [ ] The update uses η = 0.5: β ← β − 0.5∇J.

<details>
<summary>Answer</summary>

Derivation as in the stepper. At β = 0 every p = σ(0) = 0.5, so p − y = 0.5, 0.5, −0.5, −0.5. Gradient: ∂J/∂β₀ = (0.5 + 0.5 − 0.5 − 0.5)/4 = 0; ∂J/∂β₁ = (0.5×1 + 0.5×2 − 0.5×3 − 0.5×4)/4 = −2/4 = −0.5. Update: β₀ = 0 − 0.5×0 = **0**, β₁ = 0 − 0.5×(−0.5) = **0.25**. The slope rises: more hours, more likely to pass. Watch the sign: the error is p − y, not y − p.

</details>

<!-- q: idea=confusion-matrix type=apply mirrors=w-conf -->
**Task 2.** A test for a rare disease: TP = 8, FN = 2, FP = 90, TN = 900. Find accuracy, precision and recall, and say why accuracy misleads here.

<details>
<summary>Answer</summary>

Accuracy = 908/1000 = 0.908; precision = 8/98 = 0.082; recall = 8/10 = 0.8. Predicting "healthy" for everyone would score 0.99 accuracy and find no one: with rare positives, accuracy rewards ignoring them.

</details>

<!-- q: idea=decision-tree type=apply unseen="loan" mirrors=w-tree -->
**Task 3 (unseen).** A bank has 10 past loans: income high/low and repaid yes/no. High income: 4 repaid, 1 defaulted. Low income: 1 repaid, 4 defaulted. (a) Compute the Gini index of the root and the Gini gain of splitting on income. (b) Would a split on customer ID be better by this measure, and would it be useful?

<details>
<summary>Answer</summary>

(a) Root: 5 yes, 5 no: Gini 0.5. Each child (4:1): 1 − 0.64 − 0.04 = 0.32. Weighted 0.32; gain **0.18**. (b) Splitting on ID gives pure leaves, gain 0.5, the maximum, but it predicts nothing for a new customer: attributes with many values must be penalised (gain ratio) or excluded.

</details>

<!-- q: idea=logistic-regression type=apply mirrors=w-logit -->
**Task (code).** Write a Python program that performs the gradient-descent step of the worked example (β = (0, 0), η = 0.1) without a library, and prints the predictions, the log-loss and the new weights.

<details>
<summary>Answer</summary>

<!-- code: id=ch6-logit check="python3 ch6-logit.py" -->
```python
import math
data = [(1, 0), (2, 0), (3, 1), (4, 1)]
b0, b1, eta = 0.0, 0.0, 0.1
p = [1 / (1 + math.exp(-(b0 + b1 * x))) for x, _ in data]
loss = -sum(y * math.log(pi) + (1 - y) * math.log(1 - pi) for (_, y), pi in zip(data, p)) / len(data)
g0 = sum(pi - y for (_, y), pi in zip(data, p)) / len(data)
g1 = sum((pi - y) * x for (x, y), pi in zip(data, p)) / len(data)
print("p", [round(v, 4) for v in p])
print("log-loss", round(loss, 4))
print("new weights", round(b0 - eta * g0, 4), round(b1 - eta * g1, 4))
```
```text
p [0.5, 0.5, 0.5, 0.5]
log-loss 0.6931
new weights 0.0 0.05
```

</details>
