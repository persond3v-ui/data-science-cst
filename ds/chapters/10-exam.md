# Chapter 10: The exam

<!-- contents -->
- [10.1 The paper and its frames](#101-the-paper-and-its-frames)
- [10.2 Mock paper A](#102-mock-paper-a)
- [10.3 Mock paper B](#103-mock-paper-b)
<!-- /contents -->

## 10.1 The paper and its frames

<!-- teaches: exam-blueprint = blueprint, question frame, marks layout -->
### What the paper will look like

No past paper of OECCS701G is public yet, so this blueprint is **inferred**, not copied: from the syllabus's eight modules and their lecture hours, and from the pattern Kolkata engineering colleges commonly use for a 3-credit theory paper: full marks 70 in three hours, a compulsory group of short questions, then a choice of 5-mark and 15-mark questions. Check the pattern with your teacher in the first week; the frames below work for any split of the marks.

<!-- risk: inferred paper pattern; confirm against the first official paper -->

| Group | Questions | Marks | What it tests |
|---|---|---|---|
| A | 10 compulsory, 1 mark each (MCQ or one line) | 10 | definitions, formulas, which-test-when |
| B | 3 of 5, 5 marks each | 15 | one idea explained, one derivation, or one short numerical |
| C | 3 of 5, 15 marks each (often 5 + 10 or 7 + 8) | 45 | a full numerical with interpretation, plus a theory part |

**Where the marks come from.** Teachers set questions roughly in proportion to lecture hours. The syllabus gives 40 hours: Module 1: 3, Module 2: 4, Module 3: 8, Module 4: 6, Module 5: 4, Module 6: 4, Module 7: 5, Module 8: 6. Regression and ANOVA (Module 3) alone is a fifth of the course, and Modules 3, 4 and 8 together are half of it. So the order of study for marks is: chapters 4, 5, 2–3, then 8, 9.

<!-- remember: id=weights kind=pairs hook="Regression Rules Half" -->
> **Remember: where the hours (and the marks) are** · *Regression Rules Half*
>
> - **Module 3, regression and ANOVA** — 8 of 40 hours, the largest single share
> - **Modules 4 and 8, ML regression and prescriptive analytics** — 6 hours each
> - **Modules 3, 4, 8 together** — 20 of 40 hours: half the paper

### Five kinds of question, five frames

Every question in a statistics or ML paper is one of five kinds. Recognise the kind from the verb, then write the frame.

<!-- remember: id=qkinds kind=list hook="Define, Derive, Compute, Compare, Trace" -->
> **Remember: the five kinds of question** · *Define, Derive, Compute, Compare, Trace*
>
> 1. **D**efine or explain: "What is…", "Explain…" → definition, formula with symbols, example, when used
> 2. **D**erive: "Show that…", "Derive…" → start, each step with its rule, the result, the check (§1.2, §4.1)
> 3. **C**ompute: "Find…", "Test…", "Fit…" → table, formula with numbers, result, interpretation in words
> 4. **C**ompare: "Differentiate…", "Compare…" → one line each, a table of 4 to 6 rows, an example
> 5. **T**race an algorithm: "Apply k-means / Apriori / kNN…" → the state after each step, as the stepper shows

<!-- worked: id=w-frame15 type=fifteen-mark -->
**Worked: a 15-mark question, planned.** *Q. (a) Derive the least-squares estimates of the slope and intercept. (b) For the class of eight, fit the line of marks on hours, find R², and interpret the slope. (c) Is the slope significant at 5%?*

**Answer layout.**

```text
(a) Derive frame, 5 marks: S(b₀, b₁), two partial derivatives, normal equations, solve.
(b) Compute frame, 7 marks: the x, y, x², xy table with sums, b₁, b₀, the line, R², "each hour ≈ 5 marks".
(c) Compute frame, 3 marks: H₀: β₁ = 0, t = b₁/SE(b₁) with df n − 2, p-value, decision.
Time: about 25 minutes. Write the headings (a), (b), (c) even if a part is short.
```

Part (a) is the derivation stepper of §4.1. The working for (b) and (c) is the engine output of §4.1: practise reproducing it from memory with the explore's numbers changed.

### What goes wrong in the exam hall

**Numbers without words.** A 15-mark numerical has an interpretation mark: "b₁ = 5.07: each extra weekly hour is associated with about 5 more marks" earns it; "b₁ = 5.07" alone does not. **No formula line.** Write the formula with symbols before substituting; if the arithmetic slips, the method still scores. **Skipping the hypotheses.** Every test answer starts with H₀ and H₁ and α, even when the question forgets to ask. **Rounding too early.** Keep four decimals in sums and intermediate values, and round only the final answer; rounding x̄ to one decimal before computing deviations can move b₁ visibly. **Running out of time on Group C.** Budget 8 minutes per Group B question and 25 per Group C question, leave 15 minutes for Group A and a final read, and start with the question whose frame you can see at once.

**How to revise with this book.** For each chapter: open the explores and change the numbers until you can predict every output before it appears; then press "New values" and work the answer on paper before you check it. Redo every worked example with the answer covered. Finally, sit the mock paper below against the clock, mark it with the answers, and go back to the section named in each answer you missed.

### Group A: one-line answers that are often asked

| Question | Answer |
|---|---|
| Why divide by n − 1 in the sample variance? | the deviations are from x̄, losing one degree of freedom; it makes s² unbiased |
| What does a p-value of 0.03 mean? | data this extreme would occur 3% of the time if H₀ were true |
| df of a chi-square test on an r × c table | (r − 1)(c − 1) |
| Range of r; what r = 0 means | −1 to +1; no straight-line relation (there may be a curve) |
| R² = 0.8 means | the model explains 80% of the variation in y |
| The F statistic of one-way ANOVA | MSB / MSW, df (k − 1, N − k) |
| Which penalty can set a coefficient to 0? | the L1 (Lasso) penalty |
| Is kNN model-based? | no: algorithmic (non-parametric), a lazy learner |
| P(type I error) | α |
| The least-squares line passes through | the point of means (x̄, ȳ) |
| Why is a 100% training accuracy suspicious? | it usually means overfitting: high variance, poor on new data |
| Odds ratio from a logistic coefficient β₁ | e^β₁ per unit of x |
| Entropy of a 50:50 two-class node | 1 bit |
| What are support vectors? | the training points on the margin; they alone fix the SVM boundary |
| Bagging cuts ___; boosting cuts ___ | variance; bias |
| Why do networks need non-linear activations? | without them all layers collapse into one linear map |
| Lift of A ⇒ B | confidence(A ⇒ B) / support(B); above 1 means positive association |
| The three phases of MapReduce | map, shuffle, reduce |
| The Q-learning target | r + γ·max Q(s′, a′) |
| Beta(a, b) prior, k successes in n | posterior Beta(a + k, b + n − k) |

**Check yourself**

<!-- q: idea=exam-blueprint type=decide mirrors=w-frame15 -->
1. Which frame does each question need? (a) "Differentiate between Ridge and Lasso." (b) "Apply k-means with k = 2 to these six points." (c) "Show that the residuals of a least-squares line sum to zero."

<details>
<summary>Answer</summary>

(a) Compare. (b) Trace an algorithm. (c) Derive: Σeᵢ = Σ(yᵢ − b₀ − b₁xᵢ) = 0 is exactly the first normal equation.

</details>

<!-- q: idea=exam-blueprint type=recall -->
2. Which three modules carry half the lecture hours?

<details>
<summary>Answer</summary>

Module 3 (regression and ANOVA, 8 h), Module 4 (ML regression, 6 h) and Module 8 (prescriptive analytics, 6 h): 20 of 40 hours.

</details>

## 10.2 Mock paper A

*Modules 1 to 5. Time: 3 hours. Full marks: 70. Attempt Group A, any three from Group B and any three from Group C. Write the answer before opening it.*

**Group A** (10 × 1 = 10)

<!-- q: idea=exam-blueprint type=recall -->
1. (a) State the relation between SST, SSE and R². (b) Give the df of a two-sample pooled t-test with samples of 9 and 12. (c) What is the median of 3, 9, 4, 7, 5? (d) For N(50, 5²), what z does 60 have? (e) Name the test for association between two categorical variables. (f) Write the Ridge objective. (g) In kNN, what does a larger k do to variance? (h) Give the formula for a weighted mean. (i) What is a type II error? (j) What is the expected value of a Binomial(20, 0.3)?

<details>
<summary>Answer</summary>

(a) R² = 1 − SSE/SST. (b) 9 + 12 − 2 = 19. (c) 5. (d) z = 2. (e) The chi-square test of independence. (f) min Σ(y − ŷ)² + λΣβⱼ². (g) Lowers it (smoother predictions, more bias). (h) Σwᵢxᵢ / Σwᵢ. (i) Keeping H₀ when it is false. (j) np = 6.

</details>

**Group B** (3 × 5 = 15)

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
2. Explain type I and type II errors with the table of decisions, and say how each can be reduced.

<details>
<summary>Answer</summary>

The 2×2 table of §3.1; type I (reject a true H₀) has probability α, reduced by choosing a smaller α; type II (keep a false H₀) has probability β, reduced by a larger sample (or a larger α); power = 1 − β.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
3. Show that the value of c minimising Σ(xᵢ − c)² is the mean, and that it is a minimum.

<details>
<summary>Answer</summary>

dS/dc = −2Σ(xᵢ − c) = 0 ⇒ Σxᵢ = nc ⇒ c = x̄; d²S/dc² = 2n > 0, a minimum (§1.2).

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
4. Differentiate between model-based and algorithmic methods, with one example of each.

<details>
<summary>Answer</summary>

Model-based: assumes a form, learns few parameters, interpretable, wrong if the form is wrong (OLS). Algorithmic: no form, predicts from stored examples by a rule, flexible, needs more data (kNN) (§5.1).

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
5. Find P(40 < X < 70) for X ~ N(55, 10²), and state the empirical rule.

<details>
<summary>Answer</summary>

z = −1.5 and 1.5: Φ(1.5) − Φ(−1.5) = 0.8664. The empirical rule: about 68%, 95%, 99.7% of values within 1, 2, 3 standard deviations.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
6. In a 2×2 table, observed counts are 20, 30 / 30, 20. Compute χ² and decide at 5%.

<details>
<summary>Answer</summary>

Every expected count is 25; each (O − E)²/E = 25/25 = 1; χ² = 4 > 3.841 (df 1): reject independence.

</details>

**Group C** (3 × 15 = 45)

<!-- q: idea=exam-blueprint type=build mirrors=w-frame15 -->
7. (a) Derive the normal equations of simple linear regression. (8) (b) For x = 1, 2, 3, 4, 5 and y = 3, 5, 6, 8, 11, fit the line and predict y at x = 6. (7)

<!-- checklist: id=mock7 -->
- [ ] Both partial derivatives with the chain rule, set to zero.
- [ ] The two normal equations written out.
- [ ] The sums 15, 33, 118, 55 in a table.
- [ ] b₁ = 1.9, b₀ = 0.9, ŷ(6) = 12.3, with the line written.

<details>
<summary>Answer</summary>

(a) §4.1 stepper. (b) Σx = 15, Σy = 33, Σxy = 118, Σx² = 55; b₁ = (5×118 − 15×33)/(5×55 − 225) = (590 − 495)/50 = 1.9; b₀ = 6.6 − 1.9×3 = 0.9; ŷ = 0.9 + 1.9x; at x = 6, ŷ = 12.3.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
8. (a) Marks under three methods: A: 10, 12, 14; B: 15, 17, 16; C: 11, 13, 12. Perform one-way ANOVA at 5% (F(2, 6) = 5.14). (10) (b) Why not three t-tests? (5)

<details>
<summary>Answer</summary>

(a) Means 12, 16, 12; grand mean 13.33; SSB = 3[(1.33)² + (2.67)² + (1.33)²] = 32; SSW = 8 + 2 + 2 = 12; F = (32/2)/(12/6) = 8 > 5.14: reject H₀. (b) Each test has a 5% false-alarm risk; three tests together have about 14%. ANOVA keeps it at 5%.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
9. (a) Explain Ridge and Lasso, with their objectives, and why Lasso selects features. (8) (b) For centred data with Σxy = 36, Σx² = 12, find the OLS, Ridge (λ = 6) and Lasso (λ = 24) slopes, and the λ at which Lasso drops the input. (7)

<details>
<summary>Answer</summary>

(a) §5.1. (b) OLS 3; Ridge 36/18 = 2; Lasso (36 − 12)/12 = 2; dropped when λ ≥ 72.

</details>

<!-- q: idea=exam-blueprint type=apply unseen="mock-knn" mirrors=w-frame15 -->
10. (a) Six students (hours, attendance/10, result): (1, 5) fail, (2, 6) fail, (3, 8) pass, (4, 7) pass, (5, 9) pass, (2, 4) fail. Classify (3, 6) with k = 3, showing the distance table. (10) (b) What happens with k = 5, and why choose k odd? (5)

<details>
<summary>Answer</summary>

(a) Distances: √5 = 2.24, 1, 2, √2 = 1.41, 3.61, √5 = 2.24. Nearest three: (2, 6) fail 1, (4, 7) pass 1.41, (3, 8) pass 2: vote 2 pass, 1 fail: **pass**. (b) k = 5 adds the two at 2.24, both fail: 3 fail, 2 pass: **fail**; the answer depends on k, and odd k avoids ties between two classes.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
**Task (code).** Write a Python program that checks your answer to question 8: it prints SSB, SSW and F for the three methods, computed by the formulas. Run it and compare with the hand working.

<details>
<summary>Answer</summary>

<!-- code: id=ch10-anova check="python3 ch10-anova.py" -->
```python
groups = [[10, 12, 14], [15, 17, 16], [11, 13, 12]]
allv = [v for g in groups for v in g]
grand = sum(allv) / len(allv)
ssb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups)
ssw = sum((v - sum(g) / len(g)) ** 2 for g in groups for v in g)
k, N = len(groups), len(allv)
print("SSB", round(ssb, 4), "SSW", round(ssw, 4))
print("F", round((ssb / (k - 1)) / (ssw / (N - k)), 4))
```
```text
SSB 32.0 SSW 12.0
F 8.0
```

</details>

## 10.3 Mock paper B

*Modules 5 to 8. Time: 3 hours. Full marks: 70. Attempt Group A, any three from Group B and any three from Group C. Write the answer before opening it.*

**Group A** (10 × 1 = 10)

<!-- q: idea=exam-blueprint type=recall -->
1. (a) σ(0) = ? (b) Write the formula for precision. (c) The Gini index of a node with 3 of one class and 1 of another. (d) The margin of an SVM with w = (6, 8). (e) About what fraction of points is out-of-bag for one bootstrap sample? (f) ReLU(−2) = ? (g) Define the support of a rule A ⇒ B. (h) Which linkage tends to form chains? (i) Beta(1, 1) prior and 4 successes in 4 trials: the posterior? (j) The return of rewards 2, 2 with γ = 0.5.

<details>
<summary>Answer</summary>

(a) 0.5. (b) TP/(TP + FP). (c) 1 − 0.5625 − 0.0625 = 0.375. (d) 2/10 = 0.2. (e) e⁻¹ ≈ 0.368. (f) 0. (g) The fraction of transactions containing both A and B. (h) Single. (i) Beta(5, 1). (j) 2 + 0.5 × 2 = 3.

</details>

**Group B** (3 × 5 = 15)

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
2. Explain the bias-variance trade-off with a sketch, and say how to tell underfitting from overfitting.

<details>
<summary>Answer</summary>

§6.1: error = bias² + variance + noise; the sketch of bias² falling, variance rising, test error a U. Underfitting: training and test error both high; overfitting: training error low, test error high.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
3. TP = 30, FP = 20, FN = 10, TN = 40. Find accuracy, precision, recall and F1.

<details>
<summary>Answer</summary>

Accuracy 70/100 = 0.7; precision 30/50 = 0.6; recall 30/40 = 0.75; F1 = 2(0.6)(0.75)/1.35 = 0.667.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
4. Differentiate between bagging and boosting.

<details>
<summary>Answer</summary>

Bagging: models trained independently (in parallel) on bootstrap samples, equal votes, cuts variance, suits deep trees (random forests). Boosting: models trained in sequence on reweighted data, weighted votes (α), cuts bias, suits weak learners, sensitive to noisy labels (§7.1).

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
5. Describe MapReduce for counting words, and say why Spark is faster for iterative learning.

<details>
<summary>Answer</summary>

Map emits (word, 1); shuffle groups pairs by word; reduce sums them (§8.3). Spark keeps intermediate data in memory instead of writing it to disk after each step, so algorithms that repeat a pass (gradient descent, k-means) avoid a disk round-trip every iteration.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
6. Q(s, a) = 1, reward 2, best next Q = 4, γ = 0.5, α = 0.5. Do one Q-learning update, and explain exploration against exploitation.

<details>
<summary>Answer</summary>

Target = 2 + 0.5 × 4 = 4; TD error = 3; new Q = 1 + 1.5 = 2.5. Exploitation takes the best known action; exploration tries others to learn their value; ε-greedy explores with probability ε (§9.1).

</details>

**Group C** (3 × 15 = 45)

<!-- q: idea=exam-blueprint type=build mirrors=w-frame15 -->
7. (a) Derive the gradient of the log-loss of logistic regression. (7) (b) Data (x, y): (0, 0), (1, 0), (2, 1), (3, 1). From β = (0, 0) with η = 1, find the log-loss and do one gradient step. (8)

<!-- checklist: id=mockb7 -->
- [ ] σ′ = σ(1 − σ) and the chain rule give ∂J/∂βⱼ = (1/n)Σ(p − y)xⱼ.
- [ ] Every p = 0.5 at β = 0; the errors p − y are 0.5, 0.5, −0.5, −0.5.
- [ ] The log-loss is ln 2 = 0.6931.
- [ ] ∂J/∂β₀ = 0 and ∂J/∂β₁ = (0 + 0.5 − 1 − 1.5)/4 = −0.5.
- [ ] The new weights are β₀ = 0, β₁ = 0.5.

<details>
<summary>Answer</summary>

(a) The §6.2 stepper. (b) As in the checklist: β = (0, 0.5).

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
8. A node holds 4 yes and 4 no. Attribute A splits it into (3 yes, 1 no) and (1 yes, 3 no); attribute B into (2 yes, 2 no) and (2 yes, 2 no). (a) Compute the information gain of each and choose the split. (10) (b) Repeat with the Gini index. (5)

<details>
<summary>Answer</summary>

(a) Root H = 1. A: each child H(0.75, 0.25) = 0.8113, gain **0.1887**; B: each child H = 1, gain 0. Split on A. (b) Root Gini 0.5; A's children 0.375 each, gain **0.125**; B's 0.5, gain 0. Same choice.

</details>

<!-- q: idea=exam-blueprint type=apply unseen="mockb-kmeans" mirrors=w-frame15 -->
9. (a) Run k-means with k = 2 on (1, 1), (2, 1), (1, 2), (8, 8), (9, 8), (8, 9), starting from centroids (1, 1) and (2, 1). Show every iteration and give the final WCSS. (10) (b) The starting centroids were badly chosen. What did that cost, and how is it avoided in practice? (5)

<details>
<summary>Answer</summary>

(a) Iteration 1: (1, 1) and (1, 2) join C1; (2, 1), (8, 8), (9, 8), (8, 9) join C2. Centroids (1, 1.5) and (6.75, 6.5). Iteration 2: (2, 1) moves to C1 (distance 1.12 against 7.27). Centroids (1.333, 1.333) and (8.333, 8.333). Iteration 3: nothing moves. WCSS = 1.333 + 1.333 = **2.667**. (b) An extra iteration here; in general a worse local minimum. Use several random starts and keep the lowest WCSS, or k-means++ (§8.1).

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
10. (a) A Beta(2, 2) prior on a pass rate; 8 of 10 pass. Give the posterior, its mean and its MAP. (7) (b) P(Rain) = 0.3, P(Sprinkler) = 0.5, independent; P(Wet | R, S) = 1, P(Wet | R, ¬S) = 0.8, P(Wet | ¬R, S) = 0.6, P(Wet | ¬R, ¬S) = 0. Find P(Wet) and P(Rain | Wet). (8)

<details>
<summary>Answer</summary>

(a) Beta(10, 4); mean 10/14 = **0.714**; MAP 9/12 = **0.75**. (b) Joint terms 0.15, 0.12, 0.21, 0: P(Wet) = **0.48**; P(Rain | Wet) = 0.27/0.48 = **0.5625**.

</details>

<!-- q: idea=exam-blueprint type=apply mirrors=w-frame15 -->
**Task (code).** Write a Python program that checks question 8: it prints the information gain and the Gini gain of attributes A and B.

<details>
<summary>Answer</summary>

<!-- code: id=ch10-gain check="python3 ch10-gain.py" -->
```python
import math
def H(c):
    n = sum(c)
    return -sum(k / n * math.log2(k / n) for k in c if k)
def G(c):
    n = sum(c)
    return 1 - sum((k / n) ** 2 for k in c)
root = [4, 4]
splits = {"A": [[3, 1], [1, 3]], "B": [[2, 2], [2, 2]]}
for name, kids in splits.items():
    n = sum(map(sum, kids))
    for f, label in ((H, "info gain"), (G, "Gini gain")):
        gain = f(root) - sum(sum(k) / n * f(k) for k in kids)
        print(name, label, round(gain, 4))
```
```text
A info gain 0.1887
A Gini gain 0.125
B info gain 0.0
B Gini gain 0.0
```

</details>
