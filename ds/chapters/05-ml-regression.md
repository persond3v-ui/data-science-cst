# Chapter 5: Machine learning: regression and nearest neighbours

<!-- contents -->
- [5.1 Learning from data: OLS, Ridge and Lasso](#51-learning-from-data-ols-ridge-and-lasso)
- [5.2 k-nearest neighbours](#52-k-nearest-neighbours)
- [5.3 Practice](#53-practice)
<!-- /contents -->

## 5.1 Learning from data: OLS, Ridge and Lasso

### Same line, new question

Chapter 4 fitted a line to explain the data we had. Machine learning asks a sharper question: **how well will the model predict data it has not seen?** A model that memorises its training data can fit it perfectly and still predict badly. Everything in this chapter and the next is about that gap.

<!-- define: id=model-vs-algorithm official="Model-based and algorithmic methods" aka="model-based, algorithmic, parametric, non-parametric, training set, test set" -->
> **Model-based and algorithmic methods** · a **model-based** (parametric) method assumes a form for the relation, such as a line, and learns its few parameters; an **algorithmic** (non-parametric) method assumes no form and predicts straight from the stored examples by a rule, such as "average the nearest neighbours". (§5.2)
>
> **Background.** Both are judged the same way: fit on a **training set**, measure error on a separate **test set** the model never saw. OLS is model-based; k-nearest neighbours (§5.2) is algorithmic. Model-based methods need less data and are easy to interpret but are wrong if the form is wrong; algorithmic ones adapt to any shape but need more data and say little about *why*.
>
> **Example.** Predicting marks: OLS learns two numbers ($b_0$, $b_1$); kNN keeps all eight students and averages the nearest ones. (§5.2)
>
> **Not to be confused with.** Supervised and unsupervised: both kinds here are supervised (they learn from known answers).
>
> **Used for.** The Module 4 question "differentiate algorithmic and model-based frameworks".

<!-- remember: id=mb-vs-alg kind=pairs hook="Form or Neighbours" -->
> **Remember: model-based against algorithmic** · *Form or Neighbours*
>
> - **Model-based** — assumes a **form** (a line); learns a few parameters; interpretable; wrong if the form is wrong
> - **Algorithmic** — uses the **neighbours** or a rule; no form assumed; flexible; needs more data

### Why shrink the coefficients

With many inputs, OLS chases the noise in the training set: coefficients grow large and swing wildly when two inputs are correlated (multicollinearity, §4.2). **Regularisation** adds a penalty on large coefficients to the sum of squares, trading a little training error for a model that predicts new data better. (§5.1)

<!-- define: id=regularisation official="Regularisation" aka="regularization, penalty, shrinkage, lambda" symbol="λ" -->
> **Regularisation** · adding a penalty $\lambda \times (\text{size of the coefficients})$ to the training error, so the fit prefers small coefficients.
>
> **Background.** $\lambda \ge 0$ is a **tuning parameter**: $\lambda = 0$ gives OLS; a large $\lambda$ shrinks every coefficient towards 0. It is chosen by cross-validation (chapter 6). Inputs must be **standardised** first, or the penalty punishes inputs measured in small units unfairly.
>
> **Example.** Ridge and Lasso, below.
>
> **Not to be confused with.** Normalising the data, which changes the inputs, not the objective.
>
> **Used for.** Ridge, Lasso, logistic regression with a penalty, weight decay in neural networks.

<!-- define: id=ridge official="Ridge regression" aka="ridge, L2 penalty, Tikhonov" symbol="λΣβ²" -->
> **Ridge regression** · least squares plus an L2 penalty: minimise $\sum (y_i - \hat y_i)^2 + \lambda \sum_j \beta_j^2$; solution $\hat\beta = (X^\top X + \lambda I)^{-1} X^\top y$.
>
> **Background.** Adding $\lambda I$ makes $X^\top X$ invertible even under multicollinearity. Ridge shrinks all coefficients smoothly towards 0 but never makes one exactly 0.
>
> **Example.** One centred input with $S_{xy} = 30$, $S_{xx} = 10$: OLS slope 3; Ridge with λ = 5 gives 30/(10 + 5) = 2.
>
> **Not to be confused with.** Lasso, which can set coefficients to exactly 0.
>
> **Used for.** Many correlated inputs; lab 5(B).

<!-- define: id=lasso official="Lasso regression" aka="lasso, L1 penalty" symbol="λΣ|β|" -->
> **Lasso regression** · least squares plus an L1 penalty: minimise $\sum (y_i - \hat y_i)^2 + \lambda \sum_j |\beta_j|$.
>
> **Background.** Because $|\beta|$ has a corner at 0, the best $\beta$ is often exactly 0: Lasso **selects features**. For one centred input the solution is the **soft threshold** $\hat\beta = \text{sign}(S_{xy})\max(|S_{xy}| - \lambda/2, 0)/S_{xx}$. There is no closed form with many inputs; it is solved by coordinate descent.
>
> **Example.** With $S_{xy} = 30$, $S_{xx} = 10$: λ = 20 gives (30 − 10)/10 = 2; λ = 60 or more gives 0, the input dropped.
>
> **Not to be confused with.** Ridge, which shrinks but keeps every input.
>
> **Used for.** Choosing a few important inputs from many; lab 5(C).

Slide λ and watch the two coefficients: Ridge bends smoothly towards zero, Lasso falls in a straight line and stops dead at zero.

<!-- explore: id=shrink title="Ridge shrinks, Lasso selects: the slope as λ grows"
in: sxy = 30 [-60..60 step 1] "Sxy = Σ(x − x̄)(y − ȳ)"; sxx = 10 [1..50 step 1] "Sxx = Σ(x − x̄)²"; lam = 20 [0..100 step 1] "λ"
out: ols = sxy/sxx "OLS slope" fmt=.3f; ridge = sxy/(sxx + lam) "Ridge slope" fmt=.3f; lasso = (sxy > 0 ? 1 : -1)*max(abs(sxy) - lam/2, 0)/sxx "Lasso slope" fmt=.3f
plot: curve sxy/(sxx+x) x=0..100 label="Ridge" cls=blue
plot: curve (sxy>0?1:-1)*max(abs(sxy)-x/2,0)/sxx x=0..100 label="Lasso" cls=red
plot: vline lam
axis: xlabel="λ" ylabel="slope"
check: ridge tol=0.01; lasso tol=0.01
-->

![Ridge shrinks, Lasso selects: the slope as λ grows](fig/05-ml-regression/shrink.x.svg)

*Figure: Ridge shrinks, Lasso selects: the slope as λ grows. With Sxy = Σ(x − x̄)(y − ȳ) = 30, Sxx = Σ(x − x̄)² = 10, λ = 20: OLS slope = 3.000; Ridge slope = 1.000; Lasso slope = 2.000.*

<!-- formula: id=ridge-f explore=shrink -->
> **Formula: Ridge and Lasso objectives**
>
> $$\text{Ridge: } \min_\beta \sum_i (y_i - x_i^\top\beta)^2 + \lambda\sum_j \beta_j^2 \qquad \text{Lasso: } \min_\beta \sum_i (y_i - x_i^\top\beta)^2 + \lambda\sum_j |\beta_j|$$
>
> - $\lambda$: the penalty strength, chosen by cross-validation
> - $\beta_j$: the coefficients (the intercept is not penalised)
>
> **When.** Many inputs, correlated inputs, or a need to select features.

<!-- remember: id=ridge-lasso kind=pairs hook="Ridge Rounds, Lasso Leaves" -->
> **Remember: Ridge against Lasso** · *Ridge Rounds, Lasso Leaves*
>
> - **Ridge** — L2 penalty λΣβ²; rounds every coefficient down smoothly; keeps all inputs; closed form (XᵀX + λI)⁻¹Xᵀy
> - **Lasso** — L1 penalty λΣ|β|; leaves some coefficients at exactly 0; selects features; solved iteratively

<!-- worked: id=w-ridge type=numerical -->
**Worked: Ridge and Lasso for one input.** *Q. For centred data with Σxy = 24 and Σx² = 8, find the OLS, Ridge (λ = 4) and Lasso (λ = 16) slopes. For which λ does Lasso drop the input?*

**Answer layout.**

```text
OLS = Sxy/Sxx (1) → Ridge = Sxy/(Sxx + λ) (1) → Lasso soft threshold (2) → the λ where |Sxy| − λ/2 reaches 0 (1).
```

OLS = 24/8 = **3**. Ridge = 24/(8 + 4) = **2**. Lasso = (24 − 16/2)/8 = 16/8 = **2**. Lasso drops the input when λ/2 ≥ 24, that is **λ ≥ 48**.

### In Python (lab assignment 5)

<!-- code: id=shrink-py -->
```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
rng = np.random.default_rng(0)
x1 = rng.normal(size=50); x2 = x1 + rng.normal(scale=0.05, size=50)   # two nearly identical inputs
y = 3 * x1 + rng.normal(size=50)
X = np.c_[x1, x2]
for name, m in [("OLS", LinearRegression()), ("Ridge", Ridge(alpha=5)), ("Lasso", Lasso(alpha=0.2))]:
    print(f"{name:5}", np.round(m.fit(X, y).coef_, 3))
```
```text
OLS   [0.567 2.457]
Ridge [1.415 1.433]
Lasso [0.891 1.889]
```

OLS splits the effect wildly between the two copies; Ridge shares it; Lasso keeps one and drops the other. (sklearn calls λ `alpha` and scales the Lasso loss by 1/(2n).)

### What goes wrong

**Not standardising** before penalising. **Choosing λ on the test set**: then the test error is no longer an honest estimate; choose λ by cross-validation on the training data. **Reading a Lasso zero as "no effect"**: with two correlated inputs Lasso keeps one at random; the dropped one may matter just as much.

**Check yourself**

<!-- q: idea=lasso type=explain wrong="ridge can set coefficients to exactly zero" -->
1. Why can Lasso set a coefficient to exactly zero while Ridge cannot?

<details>
<summary>Answer</summary>

The L1 penalty |β| has a corner at 0, so for a whole range of data the minimum sits exactly there; the L2 penalty β² is smooth at 0, so the minimum moves towards 0 but never reaches it.

</details>

<!-- q: idea=ridge type=apply mirrors=w-ridge -->
2. With Σxy = 50 and Σx² = 20 (centred), find the Ridge slope for λ = 5 and the Lasso slope for λ = 40.

<details>
<summary>Answer</summary>

Ridge 50/25 = **2**; Lasso (50 − 20)/20 = **1.5**.

</details>

<!-- q: idea=model-vs-algorithm type=recall -->
3. Name one model-based and one algorithmic method, and one advantage of each.

<details>
<summary>Answer</summary>

OLS (model-based): few parameters, interpretable. kNN (algorithmic): no assumed form, fits any shape. (§5.2)

</details>

## 5.2 k-nearest neighbours

<!-- define: id=knn official="k-nearest neighbours (kNN)" aka="kNN, KNN, nearest neighbour, Euclidean distance" symbol="k" -->
> **k-nearest neighbours (kNN)** · predicts a new point from the $k$ training points closest to it: the majority class (classification) or the mean value (regression).
>
> **Background.** Distance is usually **Euclidean**, $d = \sqrt{\sum_j (q_j - x_j)^2}$, so inputs must be on comparable scales. Small $k$ follows the training data closely (low bias, high variance); large $k$ smooths (high bias, low variance). Odd $k$ avoids ties in two-class votes. Nothing is learned in advance: kNN is a **lazy learner**, and all the work happens at prediction.
>
> **Example.** Below.
>
> **Not to be confused with.** k-means (§8.1), which groups unlabelled points; kNN predicts labels from labelled ones.
>
> **Used for.** Lab 5; the kNN numericals.

<!-- worked: id=w-knn type=numerical -->
**Worked: kNN classification by hand.** *Q. Students with (hours, attendance/10) and result: (2, 6) fail, (3, 7.2) fail, (4, 7.5) pass, (5, 7) pass, (6, 8.5) pass, (2.5, 5) fail. Classify a student with (3.5, 6.5) using k = 3.*

**Answer layout.**

```text
Distance from the query to every point, formula shown once (2) → rank (1) → the k nearest and their vote (1) → prediction (1).
```

<!-- engine: stats do=knn query="3.5, 6.5" k=3 steps=knn-steps
hours, attendance, result
2, 6, fail
3, 7.2, fail
4, 7.5, pass
5, 7, pass
6, 8.5, pass
2.5, 5, fail
-->

<!-- engine-out: knn-steps (made by scripts/us_engine.py; do not edit) -->
Query point (3.5, 6.5); euclidean distance √((3.5 − xⱼ)² + (6.5 − xⱼ)²).

| # | hours | attendance | result | distance | rank |
|---|---|---|---|---|---|
| 1 | 2 | 6 | fail | 1.5811 | 3 |
| 2 | 3 | 7.2 | fail | 0.8602 | 1 |
| 3 | 4 | 7.5 | pass | 1.118 | 2 |
| 4 | 5 | 7 | pass | 1.5811 | 4 |
| 5 | 6 | 8.5 | pass | 3.2016 | 6 |
| 6 | 2.5 | 5 | fail | 1.8028 | 5 |

**Vote of the 3 nearest:** fail: 2, pass: 1. **Prediction: fail.**

![Animation in 9 steps: Distances to the query, then the nearest. It starts with distance for 1 and ends with rank for 1: Neighbour 3: point 1, label fail.](fig/05-ml-regression/knn-steps.gif)
<!-- /engine-out -->

**Check yourself**

<!-- q: idea=knn type=apply mirrors=w-knn -->
1. kNN regression: the 3 nearest neighbours of a house have prices 40, 46 and 52 lakh. Predict its price.

<details>
<summary>Answer</summary>

The mean, (40 + 46 + 52)/3 = **46 lakh**.

</details>

<!-- q: idea=knn type=explain wrong="kNN does not need scaled inputs" -->
2. Hours range from 2 to 9 and income from 20,000 to 90,000 rupees. What goes wrong if you run kNN on the raw values?

<details>
<summary>Answer</summary>

Income differences dwarf hour differences, so the distance is decided by income alone. Standardise (z-scores) or rescale each input first.

</details>

## 5.3 Practice

<!-- q: idea=ridge type=build mirrors=w-ridge -->
**Task 1 (build).** Write a 5-mark answer to "Compare Ridge and Lasso regression", with both objectives, one numerical example and when to use each.

<!-- checklist: id=ridge-lasso-answer -->
- [ ] Both objectives with their penalties, λ named.
- [ ] Ridge's closed form; Lasso's soft threshold for one input.
- [ ] A numerical example (Sxy, Sxx, λ) worked for both.
- [ ] Ridge for correlated inputs; Lasso for feature selection.
- [ ] Standardise first; λ by cross-validation.

<details>
<summary>Answer</summary>

Ridge: min Σ(y − ŷ)² + λΣβ², β̂ = (XᵀX + λI)⁻¹Xᵀy, shrinks all, keeps all. Lasso: min Σ(y − ŷ)² + λΣ|β|, soft threshold, sets some to 0. Example: Sxy = 24, Sxx = 8: Ridge(4) = 2, Lasso(16) = 2, Lasso(48) = 0. Ridge under multicollinearity; Lasso to select features.

</details>

<!-- q: idea=knn type=apply mirrors=w-knn -->
**Task 2.** Points A(1, 1) red, B(2, 2) red, C(4, 4) blue, D(5, 4) blue, E(3, 2) red. Classify Q(3, 3) with k = 1 and k = 3.

<details>
<summary>Answer</summary>

Distances: A √8 = 2.83, B √2 = 1.41, C √2 = 1.41, D √5 = 2.24, E 1. k = 1: E, **red**. k = 3: E, B, C → red, red, blue: **red**.

</details>

<!-- q: idea=regularisation type=apply unseen="house-prices" mirrors=w-ridge -->
**Task 3 (unseen).** A model predicts house prices from 200 inputs (rooms, area, and 198 neighbourhood indicators). It fits the training houses almost perfectly but predicts new ones badly. (a) Name the problem. (b) Which method would you try to keep only the useful inputs, and how would you choose its λ? (c) What would you check before applying it?

<details>
<summary>Answer</summary>

(a) Overfitting (high variance). (b) Lasso, which sets the useless coefficients to 0; choose λ by k-fold cross-validation on the training set (§6.1). (c) That the inputs are standardised, and keep a test set untouched for the final estimate.

</details>

<!-- q: idea=knn type=apply mirrors=w-knn -->
**Task (code).** Write a Python program that classifies (3.5, 6.5) by 3-nearest neighbours on the six students of the worked example, without a library, and prints the three neighbours and the prediction. Run it and compare with the hand working.

<details>
<summary>Answer</summary>

<!-- code: id=ch5-knn check="python3 ch5-knn.py" -->
```python
points = [((2, 6), "fail"), ((3, 7.2), "fail"), ((4, 7.5), "pass"), ((5, 7), "pass"), ((6, 8.5), "pass"), ((2.5, 5), "fail")]
q = (3.5, 6.5)
dist = lambda p: ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5
near = sorted(points, key=lambda pl: dist(pl[0]))[:3]
for p, label in near:
    print(p, label, round(dist(p), 4))
votes = [label for _, label in near]
print("prediction", max(set(votes), key=votes.count))
```
```text
(3, 7.2) fail 0.8602
(4, 7.5) pass 1.118
(2, 6) fail 1.5811
prediction fail
```

</details>

