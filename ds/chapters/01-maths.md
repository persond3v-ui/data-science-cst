# Chapter 1: The maths you need

<!-- contents -->
- [1.1 Sums, means and why squares](#11-sums-means-and-why-squares)
- [1.2 Finding the bottom of a curve: derivatives](#12-finding-the-bottom-of-a-curve-derivatives)
- [1.3 Vectors, matrices and probability rules](#13-vectors-matrices-and-probability-rules)
- [1.4 Practice](#14-practice)
<!-- /contents -->

## 1.1 Sums, means and why squares

### The running example

Every chapter of this book uses one small data set. Eight students of a CST section kept a log for a semester: hours they studied per week, attendance, and their end-semester marks out of 100. The data are made up for teaching, but they behave like real marks.

<!-- example: id=class8 title="The class of eight (synthetic data)" -->
| Student | Hours per week (x) | Attendance % | Marks (y) |
|---|---|---|---|
| Ana | 2 | 60 | 45 |
| Bikram | 3 | 72 | 50 |
| Chitra | 4 | 75 | 58 |
| Dev | 5 | 70 | 55 |
| Esha | 6 | 85 | 66 |
| Farhan | 7 | 88 | 70 |
| Gopal | 8 | 90 | 74 |
| Hema | 9 | 95 | 82 |

Data science is, at bottom, three questions asked of tables like this one: *what is typical here* (chapter 2), *is a pattern real or luck* (chapter 3), and *can I predict one column from another* (chapters 4 to 8). All three are answered with sums. So we start with how sums are written.

### Writing a sum: Σ

<!-- define: id=sigma-notation official="Summation notation (Σ)" aka="sigma notation, Σ" symbol="Σ" -->
> **Summation notation (Σ)** · a short way to write "add up these terms": $\sum_{i=1}^{n} x_i$ means $x_1 + x_2 + \dots + x_n$.
>
> **Background.** Σ is the Greek capital sigma, for "sum". The letter under it, $i$, is the **index**: it counts 1, 2, 3 up to the number on top, $n$. $x_i$ is "the i-th value of x".
>
> **Example.** For the class of eight, $\sum_{i=1}^{8} x_i = 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 = 44$ hours.
>
> **Not to be confused with.** Π (capital pi), which *multiplies* the terms; you meet it in naive Bayes (chapter 6).
>
> **Used for.** Every formula in this book.

Three rules let you move Σ around, and every derivation in this book uses them:

1. A constant comes out: $\sum c\,x_i = c \sum x_i$ (doubling every mark doubles the total).
2. Sums split: $\sum (x_i + y_i) = \sum x_i + \sum y_i$.
3. A constant summed $n$ times is $n$ times it: $\sum_{i=1}^{n} c = nc$.

<!-- remember: id=sigma-rules kind=list hook="Constants Split Neatly" -->
> **Remember: the three rules for moving Σ** · *Constants Split Neatly*
>
> 1. **C**onstant out: Σ c·xᵢ = c·Σ xᵢ
> 2. **S**plit: Σ (xᵢ + yᵢ) = Σ xᵢ + Σ yᵢ
> 3. **N** copies: Σ c over n terms = n·c

### The mean, and the one fact that matters about it

The **mean** is the sum divided by the count: $\bar x = \frac{1}{n}\sum x_i$, read "x bar". For hours, $\bar x = 44/8 = 5.5$. The single most useful fact about the mean is this: **the deviations from the mean add up to zero**.

$$\sum_{i=1}^{n} (x_i - \bar x) = \sum x_i - n\bar x = n\bar x - n\bar x = 0$$

(Rule 2 split the sum, rule 3 turned $\sum \bar x$ into $n\bar x$.) Picture the values as weights on a ruler: the mean is the point where the ruler balances. Values above it pull one way exactly as much as values below pull the other. Move the slider and watch: wherever the extra student goes, the balance point follows.

<!-- explore: id=balance title="The mean is the balance point"
in: x = [2, 3, 4, 5, 6, 7, 8, 9] "hours of the eight"; extra = 5.5 [0..20 step 0.5] "a ninth student's hours"
let: all = [x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], extra]
out: m = mean(all) "mean of nine" fmt=.3f; d = sum(all - mean(all)) "sum of deviations" fmt=.3f
plot: hist all bins=6 from=0 to=20
plot: vline m label="mean {m}"
axis: xlabel="hours per week" ylabel="students"
check: m tol=0.01
-->

![The mean is the balance point](fig/01-maths/balance.x.svg)

*Figure: The mean is the balance point. With a ninth student's hours = 5.5: mean of nine = 5.500; sum of deviations = 0.000.*

This is why squares appear everywhere. Deviations from the mean always cancel to zero, so their plain sum tells you nothing about spread. Squaring makes every deviation positive, and the sum of squared deviations, $\sum (x_i - \bar x)^2$, measures how far the values sit from their centre. It is the engine of variance (chapter 2), of least squares (chapter 4) and of k-means (chapter 8). Squares also have a smooth bottom you can find with calculus (section 1.2), which absolute values do not.

<!-- formula: id=mean explore=balance -->
> **Formula: arithmetic mean**
>
> $$\bar x = \frac{1}{n}\sum_{i=1}^{n} x_i$$
>
> - $\bar x$: the mean ("x bar")
> - $n$: how many values; $x_i$: the i-th value
>
> **When.** The typical value of a numeric column with no extreme outliers (otherwise prefer the median, chapter 2).

### Weighted means

Sometimes values do not count equally. Your semester grade point average weights each subject's grade by its credits; a grouped frequency table (chapter 2) weights each class mid-point by how many values fall in it.

<!-- define: id=weighted-mean official="Weighted mean" aka="weighted average" -->
> **Weighted mean** · the mean in which each value $x_i$ counts $w_i$ times: $\bar x_w = \frac{\sum w_i x_i}{\sum w_i}$.
>
> **Background.** When every weight is 1, it is the ordinary mean. Weights are often counts (frequencies) or importance (credits).
>
> **Example.** Grades 9 (4 credits), 7 (3 credits) and 8 (2 credits): $\bar x_w = (36 + 21 + 16)/9 = 73/9 = 8.11$.
>
> **Not to be confused with.** The mean of the three grades, $(9 + 7 + 8)/3 = 8$, which ignores the credits.
>
> **Used for.** Grouped data (chapter 2), the expected value of a random variable, and ensemble votes (chapter 7).

<!-- formula: id=wmean -->
> **Formula: weighted mean**
>
> $$\bar x_w = \frac{\sum_{i} w_i x_i}{\sum_{i} w_i}$$
>
> - $w_i$: the weight of the i-th value (a count, a credit, an importance)
> - $x_i$: the i-th value
>
> **When.** Values count unequally: grouped data, credits, probabilities as weights.

<!-- worked: id=w-gpa type=numerical -->
**Worked: a weighted mean, the way an exam wants it.** *Q. A student scores 8, 6 and 9 grade points in subjects of 3, 4 and 2 credits. Find the SGPA.*

**Answer layout.**

```text
Formula with symbols named (1) → a table of w, x, w·x with totals (2) → substitute and divide (1) → the answer with its meaning (1).
```

| Subject | Credits w | Grade x | w·x |
|---|---|---|---|
| 1 | 3 | 8 | 24 |
| 2 | 4 | 6 | 24 |
| 3 | 2 | 9 | 18 |
| **Σ** | **9** | | **66** |

SGPA = Σwx / Σw = 66 / 9 = **7.33**. The heavy 4-credit subject pulled it below the plain mean of 7.67.

**Check yourself**

<!-- q: idea=sigma-notation type=recall -->
1. Write $\sum_{i=1}^{4} 2x_i$ out in full, then simplify it with the rules for moving Σ.

<details>
<summary>Answer</summary>

$2x_1 + 2x_2 + 2x_3 + 2x_4 = 2(x_1 + x_2 + x_3 + x_4) = 2\sum_{i=1}^{4} x_i$: a constant comes out.

</details>

<!-- q: idea=sigma-notation type=explain wrong="the deviations from the mean add up to the spread" -->
2. Why can't $\sum (x_i - \bar x)$ measure how spread out the data are?

<details>
<summary>Answer</summary>

It is always 0: the deviations above the mean cancel those below exactly. Squaring them first gives a sum that grows with the spread.

</details>

<!-- q: idea=weighted-mean type=apply mirrors=w-gpa -->
3. Marks 60, 80 and 90 come from tests worth 20%, 30% and 50% of the grade. Find the weighted mean.

<details>
<summary>Answer</summary>

(0.2×60 + 0.3×80 + 0.5×90) / (0.2 + 0.3 + 0.5) = (12 + 24 + 45) / 1 = **81**.

</details>

## 1.2 Finding the bottom of a curve: derivatives

### Why a data scientist needs calculus

Every learning method in this book finds the *best* something: the best line through points, the best weights of a classifier, the best cluster centres. "Best" always means "smallest error", and the error is a sum of squares. Finding the smallest value of a function is what a **derivative** is for (§1.2, defined just below). You need only a small piece of calculus: the slope of a curve, the slope of a power, and one rule for a function inside a function.

<!-- define: id=derivative official="Derivative" aka="slope of a curve, gradient" symbol="d/dx" -->
> **Derivative** · the rate at which a function changes as its input changes: the slope of the curve at a point, written $\frac{d}{dx} f(x)$ or $f'(x)$.
>
> **Background.** At the bottom (or top) of a smooth curve the slope is zero, so **setting the derivative to 0 finds the minimum**. When a function has several inputs, the slope along one input with the others held still is a **partial derivative**, $\frac{\partial f}{\partial \beta}$; the list of all of them is the **gradient**.
>
> **Example.** $f(c) = (c - 3)^2$ has $f'(c) = 2(c - 3)$, which is 0 at $c = 3$: the bottom of the parabola.
>
> **Not to be confused with.** The value of the function: at the minimum the *slope* is 0, not the function.
>
> **Used for.** Least squares (§1.2, chapter 4), logistic regression and gradient descent (chapter 6), backpropagation (chapter 7).

Four rules are all you need:

| Rule | In symbols | Example |
|---|---|---|
| Power | $\frac{d}{dx}x^k = kx^{k-1}$ | $\frac{d}{dx}x^2 = 2x$ |
| Constant | $\frac{d}{dx}c = 0$, $\frac{d}{dx}cf = cf'$ | $\frac{d}{dx}5x^2 = 10x$ |
| Sum | $\frac{d}{dx}(f + g) = f' + g'$ | the derivative of a Σ is the Σ of derivatives |
| Chain | $\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x)$ | $\frac{d}{dx}(3 - 2x)^2 = 2(3 - 2x)(-2)$ |

<!-- remember: id=deriv-rules kind=list hook="Please Count Sums Carefully" -->
> **Remember: the four derivative rules** · *Please Count Sums Carefully*
>
> 1. **P**ower: d/dx xᵏ = k·xᵏ⁻¹
> 2. **C**onstant: a constant alone gives 0; a constant factor stays
> 3. **S**um: the derivative of a sum is the sum of the derivatives
> 4. **C**hain: outer derivative × inner derivative

### The idea of least squares, in one variable


Here is the question that chapter 4 grows into (least squares, §1.2 below): *which single number $c$ sits closest to all the hours $x_i$?* "Closest" means smallest total squared distance:

$$S(c) = \sum_{i=1}^{n} (x_i - c)^2$$

<!-- define: id=least-squares-idea official="Least squares" aka="sum of squared errors, SSE" -->
> **Least squares** · choosing the unknown (a number, a line, the weights of a model) that makes the sum of squared errors as small as possible.
>
> **Background.** It was published by Legendre (1805) and Gauss. Squared errors are smooth, so calculus finds the minimum exactly; large errors are punished more than small ones.
>
> **Example.** The number closest to the eight hours in least squares is their mean, 5.5 (derived below).
>
> **Not to be confused with.** Least absolute deviations, $\sum |x_i - c|$, whose minimiser is the median.
>
> **Used for.** Regression (chapter 4), Ridge and Lasso (chapter 5), k-means (chapter 8).

Move $c$ and watch the curve: $S(c)$ is a parabola, and its bottom sits exactly at the mean.

<!-- explore: id=sse-c title="Which c is closest to all the values? S(c) = Σ(xᵢ − c)²"
in: h = [2, 3, 4, 5, 6, 7, 8, 9] "hours of the eight"; c = 3 [0..11 step 0.25] "your guess c"
out: s = sum((h - c)^2) "S(c)" fmt=.2f; best = mean(h) "the c with the smallest S"; slope = -2*sum(h - c) "slope dS/dc" fmt=.2f
plot: curve sum((h-x)^2) x=0..11 mark=c label="S(c)"
plot: vline mean(h) label="mean" cls=red
axis: xlabel="c" ylabel="S(c)"
check: s tol=0.05
-->

![Which c is closest to all the values? S(c) = Σ(xᵢ − c)²](fig/01-maths/sse-c.x.svg)

*Figure: Which c is closest to all the values? S(c) = Σ(xᵢ − c)². With your guess c = 3: S(c) = 92.00; the c with the smallest S = 5.5; slope dS/dc = -40.00.*

The yellow dot is your guess; its slope is the derivative. Wherever you put it, the slope points downhill towards the mean, and it is zero only there. Here is the same fact derived.

<!-- steps: id=derive-mean kind=derive title="Setting dS/dc = 0 gives the mean"
start: S(c) = Σ (xᵢ − c)²
---
do: differentiate with respect to c
show: dS/dc = Σ 2(xᵢ − c)(−1) ; mark: (−1)
say: Sum rule: differentiate each term. Chain rule: the outer square gives 2(xᵢ − c), the inner xᵢ − c gives −1.
---
do: tidy the constants
show: dS/dc = −2 Σ (xᵢ − c) ; mark: −2
say: A constant factor comes out of Σ.
---
do: set the slope to zero
show: −2 Σ (xᵢ − c) = 0 ; mark: = 0
say: At the bottom of the parabola the slope is zero.
---
do: split the sum
show: Σ xᵢ − n·c = 0 ; mark: n·c
say: Split Σ(xᵢ − c) into Σxᵢ − Σc, and Σc over n terms is n·c.
---
do: solve for c
show: c = Σ xᵢ / n = x̄ ; mark: x̄
say: The least-squares centre of the data is exactly the mean.
-->
![Animation in 5 steps: Setting dS/dc = 0 gives the mean. It starts with differentiate with respect to c and ends with solve for c: The least-squares centre of the data is exactly the mean.](fig/01-maths/derive-mean.gif)

<!-- formula: id=dsse explore=sse-c -->
> **Formula: slope of the sum of squares**
>
> $$\frac{dS}{dc} = -2\sum_{i=1}^{n}(x_i - c)$$
>
> - $S(c)$: the sum of squared distances from $c$ to the values
> - $c$: the candidate centre
>
> **When.** Finding the least-squares centre; the same steps, with a line instead of $c$, derive regression in chapter 4.

<!-- worked: id=w-deriv type=derivation -->
**Worked: a derivation answer (5 marks).** *Q. Show that the value of c minimising Σ(xᵢ − c)² is the mean.*

**Answer layout.**

```text
State S(c) (1) → differentiate, naming the rule (1) → set to zero (1) → solve (1) → check it is a minimum: S''(c) = 2n > 0 (1).
```

The stepper above is the derivation. The last line an examiner looks for is the check that it is a minimum and not a maximum: $\frac{d^2S}{dc^2} = 2n > 0$, so the parabola opens upward.

### What goes wrong

Three mistakes cost marks in derivation questions. **Forgetting the inner derivative**: $\frac{d}{dc}(x_i - c)^2$ is $2(x_i - c)\cdot(-1)$, not $2(x_i - c)$; the sign flip matters, because without it you set the wrong expression to zero. **Differentiating with respect to the wrong letter**: the $x_i$ are data, fixed numbers; only the unknown ($c$ here, $\beta_0$ and $\beta_1$ in chapter 4) varies. Write "with respect to c" in your answer, and the examiner sees you know which is which. **Stopping at the slope**: a zero slope can be a maximum or a saddle as well as a minimum. One more line, the second derivative, settles it, and it is worth a mark.

Why do numerical methods (gradient descent, chapter 6) exist if setting the derivative to zero solves the problem? Because for most models the equation "slope = 0" has no closed-form solution: logistic regression and neural networks are solved by walking downhill, step by step, using the same derivative to choose the direction.

**Check yourself**

<!-- q: idea=derivative type=recall -->
1. Differentiate $f(\beta) = (7 - 2\beta)^2$.

<details>
<summary>Answer</summary>

Chain rule: $f'(\beta) = 2(7 - 2\beta)\cdot(-2) = -4(7 - 2\beta)$. It is zero at $\beta = 3.5$.

</details>

<!-- q: idea=least-squares-idea type=apply mirrors=w-deriv -->
2. Which value of $c$ minimises $\sum (x_i - c)^2$ for the marks 45, 50, 58, 55? Show the condition you solve.

<details>
<summary>Answer</summary>

$\frac{dS}{dc} = -2\sum(x_i - c) = 0$ gives $c = \bar x = (45 + 50 + 58 + 55)/4 = 52$.

</details>

<!-- q: idea=derivative type=explain wrong="at the minimum the function equals zero" -->
3. At the minimum of $S(c)$, which quantity is zero: $S$ or its slope?

<details>
<summary>Answer</summary>

The slope, $dS/dc$. $S$ itself is the smallest total squared distance, which is positive unless every value is equal.

</details>

## 1.3 Vectors, matrices and probability rules

### Tables are matrices

A data table with $n$ rows and $p$ columns is a **matrix**. With more than one input (hours *and* attendance) the formulas of chapter 4 are written with matrices, because one matrix equation replaces a page of sums.

<!-- define: id=matrix official="Matrix" aka="matrices, vector" -->
> **Matrix** · a rectangular table of numbers with $n$ rows and $p$ columns; a **vector** is a matrix with one column.
>
> **Background.** The **transpose** $X^\top$ swaps rows and columns. Two matrices multiply when the columns of the first equal the rows of the second: entry $(i, j)$ of $AB$ is row $i$ of $A$ dotted with column $j$ of $B$. The **inverse** $A^{-1}$ undoes $A$: $AA^{-1} = I$, the identity.
>
> **Example.** For the 2×2 matrix $A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$, $A^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$, and it exists only if the **determinant** $ad - bc \ne 0$.
>
> **Not to be confused with.** Multiplying entry by entry; matrix multiplication is rows times columns.
>
> **Used for.** Multiple regression (chapter 4), PCA (chapter 8), neural networks (chapter 7).

<!-- explore: id=inv2 title="A 2×2 inverse: plug in a, b, c, d"
in: a = 4 [-10..10 step 1] "a"; b = 7 [-10..10 step 1] "b"; c = 2 [-10..10 step 1] "c"; d = 6 [-10..10 step 1] "d"
let: D = a*d - b*c
out: D "determinant ad − bc"; i11 = d/D "inverse, row 1 col 1" fmt=.4f; i12 = -b/D "inverse, row 1 col 2" fmt=.4f; i21 = -c/D "inverse, row 2 col 1" fmt=.4f; i22 = a/D "inverse, row 2 col 2" fmt=.4f
check: D tol=0.001; i11 tol=0.001
-->

![A 2×2 inverse: plug in a, b, c, d](fig/01-maths/inv2.x.svg)

*Figure: A 2×2 inverse: plug in a, b, c, d. With a = 4, b = 7, c = 2, d = 6: determinant ad − bc = 10; inverse, row 1 col 1 = 0.6000; inverse, row 1 col 2 = -0.7000; inverse, row 2 col 1 = -0.2000; inverse, row 2 col 2 = 0.4000.*

### Probability rules

Classification (chapter 6) and Bayesian learning (chapter 9) are probability applied to data.

<!-- define: id=probability-rules official="Rules of probability" aka="probability rules, addition rule, multiplication rule" -->
> **Rules of probability** · the four rules that combine probabilities: complement, addition, multiplication, and total probability.
>
> **Background.** Complement: $P(\text{not } A) = 1 - P(A)$. Addition: $P(A \cup B) = P(A) + P(B) - P(A \cap B)$. Multiplication: $P(A \cap B) = P(A)\,P(B \mid A)$, and $= P(A)P(B)$ when $A$ and $B$ are **independent**. Total probability: $P(B) = P(B \mid A)P(A) + P(B \mid \text{not }A)P(\text{not }A)$.
>
> **Example.** 6 of the 8 students passed: P(pass) = 0.75, P(fail) = 0.25.
>
> **Not to be confused with.** Mutually exclusive (cannot both happen) and independent (one tells you nothing about the other): two exclusive events with positive probability are never independent.
>
> **Used for.** Every probability in chapters 2, 3, 6 and 9.

<!-- remember: id=prob-rules kind=list hook="Cats Always Meow Twice" -->
> **Remember: the four rules of probability** · *Cats Always Meow Twice*
>
> 1. **C**omplement: P(not A) = 1 − P(A)
> 2. **A**ddition: P(A or B) = P(A) + P(B) − P(A and B)
> 3. **M**ultiplication: P(A and B) = P(A)·P(B | A)
> 4. **T**otal probability: P(B) = Σ P(B | Aᵢ)·P(Aᵢ)

### Bayes' rule: turning a probability around

<!-- define: id=bayes-rule official="Bayes' rule" aka="Bayes theorem, Bayes' theorem, posterior" -->
> **Bayes' rule** · how to reverse a conditional probability: $P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$.
>
> **Background.** $P(A)$ is the **prior** (belief before the evidence), $P(B \mid A)$ the **likelihood**, $P(A \mid B)$ the **posterior** (belief after). The denominator comes from total probability.
>
> **Example.** A plagiarism checker flags 95% of copied reports and wrongly flags 5% of honest ones; 10% of reports are copied. Given a flag, the chance a report was copied is $\frac{0.95 \times 0.1}{0.95 \times 0.1 + 0.05 \times 0.9} = 0.679$: far from 95%.
>
> **Not to be confused with.** $P(B \mid A)$: "flagged given copied" (0.95) is not "copied given flagged" (0.68).
>
> **Used for.** Naive Bayes (chapter 6), Bayesian inference (chapter 9).

<!-- explore: id=bayes title="Bayes' rule: how likely is the cause, given the evidence?"
in: prior = 0.1 [0.01..0.9 step 0.01] "P(copied), the prior"; sens = 0.95 [0.5..1 step 0.01] "P(flag | copied)"; fpr = 0.05 [0..0.5 step 0.01] "P(flag | honest)"
let: pb = sens*prior + fpr*(1-prior)
out: pb "P(flag), total probability" fmt=.4f; post = sens*prior/pb "P(copied | flag), the posterior" fmt=.4f
plot: bar [prior, post] labels="prior, posterior" hot=2
axis: ylabel="probability" y=0..1
check: post tol=0.005
-->

![Bayes' rule: how likely is the cause, given the evidence?](fig/01-maths/bayes.x.svg)

*Figure: Bayes' rule: how likely is the cause, given the evidence?. With P(copied), the prior = 0.1, P(flag | copied) = 0.95, P(flag | honest) = 0.05: P(flag), total probability = 0.1400; P(copied | flag), the posterior = 0.6786.*

<!-- formula: id=bayes-f explore=bayes -->
> **Formula: Bayes' rule**
>
> $$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B \mid A)\,P(A) + P(B \mid \bar A)\,P(\bar A)}$$
>
> - $P(A)$: the prior; $P(B \mid A)$: the likelihood
> - $P(A \mid B)$: the posterior, the belief after seeing $B$
>
> **When.** You know how evidence follows from causes and need the cause given the evidence.

<!-- worked: id=w-bayes type=numerical -->
**Worked: a Bayes numerical.** *Q. 2% of transactions are fraud. A detector catches 90% of fraud and flags 3% of genuine ones. A transaction is flagged: find P(fraud | flag).*

**Answer layout.**

```text
Name the events and the three given numbers (1) → total probability for the denominator (2) → Bayes (1) → the meaning (1).
```

P(flag) = 0.9 × 0.02 + 0.03 × 0.98 = 0.018 + 0.0294 = 0.0474. P(fraud | flag) = 0.018 / 0.0474 = **0.38**. Most flags are false alarms, because fraud is rare: the prior matters.

### What goes wrong

**Reading P(B | A) as P(A | B)** is the commonest error in all of statistics, and courts and doctors make it too: it has a name, the *prosecutor's fallacy*. The fix is mechanical: write the event you *want* to the left of the bar, then use Bayes to turn the given one around. **Forgetting the denominator** gives $P(B \mid A)P(A)$, which is not a probability of anything useful; the denominator, from the rule of total probability, makes the posteriors of all causes add up to 1. **Multiplying probabilities of dependent events** as if independent: $P(A \cap B) = P(A)P(B)$ only when $B$ tells you nothing about $A$. Naive Bayes makes this assumption on purpose, and chapter 6 shows why it still works surprisingly well. For matrices, the usual slip is the order: $AB$ and $BA$ are different matrices (and often only one of them exists), and $(AB)^\top = B^\top A^\top$, with the order reversed.

**Check yourself**

<!-- q: idea=matrix type=recall -->
1. Can a 3×2 matrix multiply a 3×2 matrix? Can its transpose?

<details>
<summary>Answer</summary>

No: 2 columns against 3 rows. Yes: the transpose is 2×3, and 2×3 times 3×2 gives a 2×2 matrix (this is $X^\top X$ in chapter 4).

</details>

<!-- q: idea=bayes-rule type=apply mirrors=w-bayes wrong="P(A given B) equals P(B given A)" -->
2. A disease affects 1 in 100 people. A test is 99% sensitive and has a 2% false-positive rate. You test positive: what is the chance you have it?

<details>
<summary>Answer</summary>

P(+) = 0.99 × 0.01 + 0.02 × 0.99 = 0.0099 + 0.0198 = 0.0297. P(disease | +) = 0.0099 / 0.0297 = **0.333**.

</details>

<!-- q: idea=probability-rules type=explain wrong="exclusive events are independent" -->
3. Passing and failing the same exam: exclusive, independent, or both?

<details>
<summary>Answer</summary>

Exclusive (they cannot both happen) and therefore *not* independent: knowing you passed tells you for certain you did not fail.

</details>

## 1.4 Practice

<!-- q: idea=least-squares-idea type=build mirrors=w-deriv -->
**Task 1 (build).** Derive, without looking, the value of $c$ that minimises $S(c) = \sum (x_i - c)^2$, naming the rule at each step, and show it is a minimum.

<!-- checklist: id=derive -->
- [ ] S(c) is written with Σ and the square.
- [ ] The chain rule gives the factor 2 and the −1.
- [ ] The derivative is set to zero.
- [ ] The sum is split and Σc = nc is used.
- [ ] c = x̄, and the second derivative 2n > 0 shows a minimum.

<details>
<summary>Answer</summary>

$dS/dc = \sum 2(x_i - c)(-1) = -2\sum(x_i - c)$. Setting it to 0: $\sum x_i - nc = 0$, so $c = \bar x$. $d^2S/dc^2 = 2n > 0$: a minimum.

</details>

<!-- q: idea=weighted-mean type=apply mirrors=w-gpa -->
**Task 2.** In a class, 10 students scored 40, 25 scored 60 and 15 scored 80. Find the mean mark.

<details>
<summary>Answer</summary>

Weighted by counts: (10×40 + 25×60 + 15×80) / 50 = (400 + 1500 + 1200) / 50 = **62**.

</details>

<!-- q: idea=bayes-rule type=apply unseen="spam" mirrors=w-bayes -->
**Task 3 (unseen).** 30% of a mailbox is spam. The word "free" appears in 60% of spam and in 5% of other mail. An email contains "free": find the probability it is spam, and say in one sentence why naive Bayes classifiers use exactly this calculation.

<details>
<summary>Answer</summary>

P(free) = 0.6 × 0.3 + 0.05 × 0.7 = 0.18 + 0.035 = 0.215. P(spam | free) = 0.18 / 0.215 = **0.837**. A naive Bayes filter does this for every word, multiplying the likelihoods as if the words were independent (chapter 6).

</details>

<!-- q: idea=matrix type=apply mirrors=w-gpa -->
**Task 4.** Find the inverse of $\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$ and check it.

<details>
<summary>Answer</summary>

Determinant 2×3 − 1×1 = 5. Inverse $\frac{1}{5}\begin{bmatrix} 3 & -1 \\ -1 & 2 \end{bmatrix}$. Check: row 1 of A times column 1 of the inverse: (2×3 + 1×(−1))/5 = 1.

</details>

<!-- q: idea=weighted-mean type=apply mirrors=w-gpa -->
**Task (code).** Write a Python program that prints the weighted mean of the grades 8, 6, 9 with credits 3, 4, 2, and the plain mean, each rounded to 2 places. Run it and compare with the hand working.

<details>
<summary>Answer</summary>

<!-- code: id=ch1-wmean check="python3 ch1-wmean.py" -->
```python
grades, credits = [8, 6, 9], [3, 4, 2]
wmean = sum(g * c for g, c in zip(grades, credits)) / sum(credits)
print("weighted mean", round(wmean, 2))
print("plain mean", round(sum(grades) / len(grades), 2))
```
```text
weighted mean 7.33
plain mean 7.67
```

</details>

