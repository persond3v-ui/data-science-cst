# Chapter 4: Regression and ANOVA

<!-- contents -->
- [4.1 The least-squares line](#41-the-least-squares-line)
- [4.2 Multiple regression and ANOVA](#42-multiple-regression-and-anova)
- [4.3 Practice](#43-practice)
<!-- /contents -->

## 4.1 The least-squares line

### Predicting marks from hours

Look at the class of eight ([[ex:class8]]): more hours, more marks, roughly. A straight line $\hat y = b_0 + b_1 x$ would let us predict a ninth student's marks from their hours, and its slope would say how many marks one more hour a week is worth. But which line? Many lines pass near the points. Section 1.2 answered the one-number version of this question (the mean minimises the squared distances); here the unknown is a line. Try to find the best one yourself before the formula does it.

<!-- explore: id=fit-by-hand title="Fit the line yourself: make the sum of squared errors small"
in: b0 = 30 [0..60 step 0.5] "intercept b₀"; b1 = 5 [0..10 step 0.1] "slope b₁"
let: hx = [2, 3, 4, 5, 6, 7, 8, 9]; my = [45, 50, 58, 55, 66, 70, 74, 82]
out: sse = sum((my - (b0 + b1*hx))^2) "your SSE" fmt=.2f; best = sum((my - (intercept(hx, my) + slope(hx, my)*hx))^2) "the least-squares SSE" fmt=.2f
plot: scatter hx my label="students"
plot: line [0, 10] [b0, b0 + 10*b1] label="your line" cls=blue
axis: xlabel="hours per week" ylabel="marks" x=0..10 y=30..95
check: sse tol=1
-->

![Fit the line yourself: make the sum of squared errors small](fig/04-regression/fit-by-hand.x.svg)

*Figure: Fit the line yourself: make the sum of squared errors small. With intercept b₀ = 30, slope b₁ = 5: your SSE = 240.00; the least-squares SSE = 39.79.*

<!-- define: id=simple-regression official="Simple linear regression" aka="least-squares line, regression line, OLS, ordinary least squares, residual" symbol="ŷ = b₀ + b₁x" -->
> **Simple linear regression** · fitting the line $\hat y = b_0 + b_1 x$ that minimises the sum of squared **residuals** $e_i = y_i - \hat y_i$, the vertical gaps between the points and the line.
>
> **Background.** This is **ordinary least squares (OLS)** (§1.2). The model behind it is $y = \beta_0 + \beta_1 x + \varepsilon$, with errors $\varepsilon$ of mean 0 and constant variance; $b_0$, $b_1$ estimate $\beta_0$, $\beta_1$. The line always passes through $(\bar x, \bar y)$, and its residuals sum to 0.
>
> **Example.** For the class of eight: $\hat y = 34.61 + 5.07x$; each extra weekly hour is worth about 5 marks.
>
> **Not to be confused with.** Correlation (below), which measures the strength of a straight-line relation but predicts nothing and is symmetric in x and y.
>
> **Used for.** The regression numericals of Module 3 and lab 4; the base of every model in chapter 5.

### Deriving the formulas

The sum of squared errors depends on two unknowns now: $S(b_0, b_1) = \sum (y_i - b_0 - b_1 x_i)^2$. Set both partial derivatives (§1.2) to zero:

<!-- steps: id=derive-ols kind=derive title="The normal equations, step by step"
start: S = Σ (yᵢ − b₀ − b₁xᵢ)²
---
do: differentiate with respect to b₀
show: ∂S/∂b₀ = −2 Σ (yᵢ − b₀ − b₁xᵢ) = 0 ; mark: ∂S/∂b₀
say: Chain rule: the inner derivative with respect to b₀ is −1. Set the slope to zero.
---
do: differentiate with respect to b₁
show: ∂S/∂b₁ = −2 Σ xᵢ(yᵢ − b₀ − b₁xᵢ) = 0 ; mark: ∂S/∂b₁
say: The inner derivative with respect to b₁ is −xᵢ, so each term is weighted by xᵢ.
---
do: expand the first equation
show: Σyᵢ = n·b₀ + b₁Σxᵢ ; mark: n·b₀
say: Split the sum; Σb₀ over n terms is n·b₀. This is the first normal equation.
---
do: expand the second equation
show: Σxᵢyᵢ = b₀Σxᵢ + b₁Σxᵢ² ; mark: Σxᵢ²
say: The second normal equation. Two linear equations, two unknowns.
---
do: solve the pair for b₁
show: b₁ = (nΣxy − ΣxΣy) / (nΣx² − (Σx)²) ; mark: b₁
say: Multiply the first by Σx, the second by n, and subtract to remove b₀.
---
do: back-substitute for b₀
show: b₀ = ȳ − b₁x̄ ; mark: b₀
say: Divide the first normal equation by n: the line passes through the point of means.
-->
![Animation in 6 steps: The normal equations, step by step. It starts with differentiate with respect to b₀ and ends with back-substitute for b₀: Divide the first normal equation by n: the line passes through the point of means.](fig/04-regression/derive-ols.gif)

<!-- formula: id=ols-b1 explore=fit-by-hand -->
> **Formula: the least-squares slope and intercept**
>
> $$b_1 = \frac{n\sum x_i y_i - \sum x_i \sum y_i}{n\sum x_i^2 - \left(\sum x_i\right)^2} = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2}, \qquad b_0 = \bar y - b_1 \bar x$$
>
> - $b_1$: the slope, the change in $\hat y$ for one unit more of $x$
> - $b_0$: the intercept, $\hat y$ when $x = 0$
>
> **When.** Fitting a straight line to (x, y) pairs; the first form is the one for a table of sums.

The exam question also asks how well the line fits. One number answers that:

<!-- define: id=r-squared official="Coefficient of determination (R²)" aka="R squared, R2, R², coefficient of determination, SST" symbol="R²" -->
> **Coefficient of determination (R²)** · the fraction of the variation in $y$ that the line explains: $R^2 = 1 - \frac{SSE}{SST}$.
>
> **Background.** $SST = \sum (y_i - \bar y)^2$ is the total variation (the error of predicting everyone by the mean); $SSE = \sum e_i^2$ is what the line leaves unexplained. $R^2$ runs from 0 (no better than the mean) to 1 (every point on the line). In simple regression $R^2 = r^2$.
>
> **Example.** For the class of eight, R² = 0.964: hours explain 96.4% of the variation in marks.
>
> **Not to be confused with.** Proof of cause: a high R² says the line fits, not that hours *cause* marks.
>
> **Used for.** Judging a fit; comparing models (chapter 5 adds a penalty for complexity).

### The exam's table

<!-- worked: id=w-ols type=numerical -->
**Worked: a regression line by hand.** *Q. Fit the least-squares line of marks on hours for the class of eight, find R², and predict the marks of a student who studies 10 hours a week.*

**Answer layout.**

```text
Table: x, y, x², xy with column sums (2) → b₁ with the numbers in (1) → b₀ (1) → the line, R², the prediction with a caution (1).
```

<!-- engine: stats do=ols x=hours y=marks predict=10 steps=ols-table
hours, marks
2, 45
3, 50
4, 58
5, 55
6, 66
7, 70
8, 74
9, 82
-->

<!-- engine-out: ols-table (made by scripts/us_engine.py; do not edit) -->
| hours (x) | marks (y) | x² | xy | ŷ = b₀ + b₁x | e = y − ŷ | e² |
|---|---|---|---|---|---|---|
| 2 | 45 | 4 | 90 | 44.75 | 0.25 | 0.0625 |
| 3 | 50 | 9 | 150 | 49.8214 | 0.1786 | 0.0319 |
| 4 | 58 | 16 | 232 | 54.8929 | 3.1071 | 9.6543 |
| 5 | 55 | 25 | 275 | 59.9643 | -4.9643 | 24.6441 |
| 6 | 66 | 36 | 396 | 65.0357 | 0.9643 | 0.9298 |
| 7 | 70 | 49 | 490 | 70.1071 | -0.1071 | 0.0115 |
| 8 | 74 | 64 | 592 | 75.1786 | -1.1786 | 1.389 |
| 9 | 82 | 81 | 738 | 80.25 | 1.75 | 3.0625 |
| **44** | **500** | **284** | **2963** | **500** | **0** | **39.7857** |

The bold row holds the column sums: Σx, Σy, Σx², Σxy, and so on.

b₁ = (nΣxy − ΣxΣy) / (nΣx² − (Σx)²) = (8×2963 − 44×500) / (8×284 − 44²) = 1704 / 336 = **5.0714**

b₀ = ȳ − b₁x̄ = 62.5 − 5.0714 × 5.5 = **34.6071**

**Fitted line:** ŷ = 34.6071 + 5.0714x. The residuals sum to 0, as least squares guarantees.

SSE = Σe² = 39.7857; SST = Σ(y − ȳ)² = 1120; **R² = 1 − SSE/SST = 0.9645**: the line explains 96.4% of the variation in marks.

SE(b₁) = √(SSE/(n − 2) / Σ(x − x̄)²) = 0.3973; t = b₁ / SE(b₁) = 12.763 on 6 df, p = 0.

**Prediction** at x = 10: ŷ = 34.6071 + 5.0714 × 10 = **85.3214**.

![Animation in 16 steps: The least-squares table, row by row. It starts with x² for 1 and ends with xy for 8: Row 8: x times y; the sums of these columns go into the formulas for b₁.](fig/04-regression/ols-table.gif)
<!-- /engine-out -->

A caution belongs in the answer: 10 hours lies outside the data (2 to 9 hours), so the prediction is an **extrapolation** and less trustworthy.

### How good is the line? R² and correlation

<!-- define: id=correlation official="Correlation coefficient" aka="Pearson correlation, Spearman rank correlation, r, correlation" symbol="r" -->
> **Correlation coefficient** · Pearson's $r = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum (x_i - \bar x)^2 \sum (y_i - \bar y)^2}}$, between −1 and +1, measures the strength and direction of a straight-line relation.
>
> **Background.** $r$ has no units and is symmetric in x and y. **Spearman's** $\rho = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}$ is Pearson's r on the ranks: it measures any monotone relation and resists outliers.
>
> **Example.** Hours and marks: r = 0.982.
>
> **Not to be confused with.** The slope: r = 0.98 with slope 5 and r = 0.98 with slope 0.05 are equally strong relations on different scales.
>
> **Used for.** Exploring relations; feature selection; the correlation numericals.

<!-- remember: id=corr-facts kind=list hook="Unicorns Never Sing Sadly" -->
> **Remember: four facts about r** · *Unicorns Never Sing Sadly*
>
> 1. **U**nit-free: changing marks to percentages does not change r
> 2. **N**ot causation: r measures association only
> 3. **S**ymmetric: r(x, y) = r(y, x), unlike the regression slope
> 4. **S**quared, it is R² in simple regression

<!-- engine: stats do=corr
hours, marks
2, 45
3, 50
4, 58
5, 55
6, 66
7, 70
8, 74
9, 82
-->

<!-- engine-out: engine-132 (made by scripts/us_engine.py; do not edit) -->
| x | y | x − x̄ | y − ȳ | (x − x̄)(y − ȳ) | (x − x̄)² | (y − ȳ)² |
|---|---|---|---|---|---|---|
| 2 | 45 | -3.5 | -17.5 | 61.25 | 12.25 | 306.25 |
| 3 | 50 | -2.5 | -12.5 | 31.25 | 6.25 | 156.25 |
| 4 | 58 | -1.5 | -4.5 | 6.75 | 2.25 | 20.25 |
| 5 | 55 | -0.5 | -7.5 | 3.75 | 0.25 | 56.25 |
| 6 | 66 | 0.5 | 3.5 | 1.75 | 0.25 | 12.25 |
| 7 | 70 | 1.5 | 7.5 | 11.25 | 2.25 | 56.25 |
| 8 | 74 | 2.5 | 11.5 | 28.75 | 6.25 | 132.25 |
| 9 | 82 | 3.5 | 19.5 | 68.25 | 12.25 | 380.25 |
| **Σ** |  |  |  | **213** | **42** | **1120** |

**Pearson** r = Σ(x − x̄)(y − ȳ) / √(Σ(x − x̄)² Σ(y − ȳ)²) = 213 / √(42 × 1120) = **0.9821**.

| x | y | rank x | rank y | d² |
|---|---|---|---|---|
| 2 | 45 | 1 | 1 | 0 |
| 3 | 50 | 2 | 2 | 0 |
| 4 | 58 | 3 | 4 | 1 |
| 5 | 55 | 4 | 3 | 1 |
| 6 | 66 | 5 | 5 | 0 |
| 7 | 70 | 6 | 6 | 0 |
| 8 | 74 | 7 | 7 | 0 |
| 9 | 82 | 8 | 8 | 0 |
| **Σ** |  |  |  | **2** |

**Spearman** ρ = 1 − 6Σd² / (n(n² − 1)) = 1 − 6 × 2 / (8 × 63) = **0.9762**.
<!-- /engine-out -->

### What goes wrong

**Extrapolating** beyond the x range. **Regressing the wrong way round**: the line of y on x minimises vertical errors; the line of x on y minimises horizontal ones, and they differ unless r = ±1. **Reading the intercept literally**: "a student who studies 0 hours scores 34" is outside the data. **A curved pattern**: R² can be high while the residuals bend in a U; always look at the residual plot.

**Check yourself**

<!-- q: idea=simple-regression type=apply mirrors=w-ols -->
1. With n = 5, Σx = 15, Σy = 40, Σxy = 140, Σx² = 55, find the regression line of y on x.

<details>
<summary>Answer</summary>

b₁ = (5×140 − 15×40)/(5×55 − 15²) = (700 − 600)/(275 − 225) = 2. b₀ = 8 − 2×3 = 2. ŷ = 2 + 2x.

</details>

<!-- q: idea=r-squared type=explain wrong="a high R squared proves that x causes y" -->
2. Ice-cream sales and drowning deaths have r = 0.9. Does ice cream cause drowning? What explains r?

<details>
<summary>Answer</summary>

No. A third variable, hot weather, raises both: a **confounder**. Correlation and R² measure association, not cause.

</details>

<!-- q: idea=correlation type=recall -->
3. What is the range of r, and what does r = −1 mean?

<details>
<summary>Answer</summary>

From −1 to +1; r = −1 means every point lies exactly on a falling straight line.

</details>

## 4.2 Multiple regression and ANOVA

### Two inputs at once

Marks depend on hours *and* attendance. With $p$ inputs the model is $\hat y = b_0 + b_1 x_1 + \dots + b_p x_p$, and writing each normal equation by hand stops being practical. Matrices (§1.3) write them all at once.

<!-- define: id=multiple-regression official="Multiple linear regression" aka="multiple regression, normal equations, design matrix" symbol="β̂ = (XᵀX)⁻¹Xᵀy" -->
> **Multiple linear regression** · least squares with several inputs: $\hat{\boldsymbol\beta} = (X^\top X)^{-1} X^\top \mathbf y$, where the **design matrix** $X$ has a column of 1s (for the intercept) and one column per input.
>
> **Background.** $X^\top X \hat{\boldsymbol\beta} = X^\top \mathbf y$ are the **normal equations**, the matrix form of the two equations of §4.1. Each coefficient is the effect of its input *holding the others fixed*. If two inputs are nearly copies of each other (**multicollinearity**), $X^\top X$ is nearly singular and the coefficients become unstable: the motivation for Ridge regression (§5.1).
>
> **Example.** Marks on hours and attendance, for the class of eight, below.
>
> **Not to be confused with.** Running two simple regressions: the coefficients of a multiple regression change when inputs are correlated.
>
> **Used for.** Lab 4(A); every linear model in chapters 5 and 6.

<!-- formula: id=normal-eq -->
> **Formula: the normal equations in matrix form**
>
> $$\hat{\boldsymbol\beta} = (X^\top X)^{-1} X^\top \mathbf y$$
>
> - $X$: the n × (p + 1) design matrix, first column all 1s
> - $\mathbf y$: the column of outputs; $\hat{\boldsymbol\beta}$: the coefficients, intercept first
>
> **When.** Least squares with several inputs.

<!-- worked: id=w-mols type=numerical -->
**Worked: a multiple regression with matrices.** *Q. Fit marks on hours (x₁) and attendance (x₂) for the class of eight.*

**Answer layout.**

```text
Design matrix with the 1s column (1) → XᵀX and Xᵀy (2) → solve for β̂ (1) → interpret each coefficient "holding the other fixed" (1).
```

<!-- engine: stats do=mols y=marks
hours, attendance, marks
2, 60, 45
3, 72, 50
4, 75, 58
5, 70, 55
6, 85, 66
7, 88, 70
8, 90, 74
9, 95, 82
-->

<!-- engine-out: engine-219 (made by scripts/us_engine.py; do not edit) -->
Add a column of 1s for the intercept. The normal equations XᵀX β = Xᵀy:

$$X^\top X = \begin{bmatrix} 8 & 44 & 635 \\ 44 & 284 & 3687 \\ 635 & 3687 & 51403 \end{bmatrix}$$

$$X^\top y = \begin{bmatrix} 500 \\ 2963 \\ 40720 \end{bmatrix}$$

$$\hat\beta = (X^\top X)^{-1} X^\top y = \begin{bmatrix} 9.5413 \\ 2.918 \\ 0.465 \end{bmatrix}$$

**Fitted:** ŷ = 9.5413 + 2.918·hours + 0.465·attendance. R² = 1 − SSE/SST = 1 − 18.3458 / 1120 = **0.9836**.
<!-- /engine-out -->

### Comparing several group means: ANOVA

Three teaching methods, a few students each: do the methods differ? Three t-tests (A–B, A–C, B–C) would each risk a 5% false alarm, about 14% in all. **Analysis of variance** asks one question of all the groups at once.

<!-- define: id=anova official="One-way analysis of variance (ANOVA)" aka="ANOVA, analysis of variance, F test, F statistic, SSB, SSW" symbol="F" -->
> **One-way analysis of variance (ANOVA)** · a test of whether $k$ group means are all equal, by comparing the variation *between* groups with the variation *within* them: $F = \frac{SSB/(k - 1)}{SSW/(N - k)}$.
>
> **Background.** $SST = SSB + SSW$: the total variation splits into a between-groups part, $SSB = \sum n_j (\bar x_j - \bar{\bar x})^2$, and a within-groups part, $SSW = \sum\sum (x - \bar x_j)^2$. Under H₀ (all means equal) F follows an F distribution with $(k - 1, N - k)$ degrees of freedom. A large F says the groups differ more than chance spread explains.
>
> **Example.** Three methods with means 5, 7 and 9 and small spreads give a large F and a tiny p-value.
>
> **Not to be confused with.** Testing variances: ANOVA uses variances to test *means*.
>
> **Used for.** Lab 4(B); the F test of a regression model; designed experiments (chapter 9).

<!-- remember: id=anova-table kind=sequence hook="Sources Share Degrees, Making F" -->
> **Remember: the columns of an ANOVA table** · *Sources Share Degrees, Making F*
>
> 1. **S**ource: between groups, within groups, total
> 2. **S**um of squares: SSB, SSW, SST = SSB + SSW
> 3. **D**egrees of freedom: k − 1, N − k, N − 1
> 4. **M**ean square: MS = SS / df
> 5. **F** = MSB / MSW

<!-- worked: id=w-anova type=numerical -->
**Worked: a one-way ANOVA.** *Q. Marks under three teaching methods: A: 4, 5, 6, 5; B: 6, 7, 8, 7; C: 9, 8, 10, 9. Test at 5% whether the methods differ.*

**Answer layout.**

```text
Group table: n, mean, Σ(x − mean)² (1) → grand mean, SSB, SSW (2) → ANOVA table with F (1) → critical F, decision (1).
```

<!-- engine: stats do=anova
A, B, C
4, 6, 9
5, 7, 8
6, 8, 10
5, 7, 9
-->

<!-- engine-out: engine-267 (made by scripts/us_engine.py; do not edit) -->
| Group | n | Mean | Σ(x − x̄ⱼ)² |
|---|---|---|---|
| A | 4 | 5 | 2 |
| B | 4 | 7 | 2 |
| C | 4 | 9 | 2 |

Grand mean x̿ = 7. SSB = Σnⱼ(x̄ⱼ − x̿)² = 32; SSW = ΣΣ(x − x̄ⱼ)² = 6.

**ANOVA table.**

| Source | SS | df | MS = SS/df | F |
|---|---|---|---|---|
| Between groups | 32 | 2 | 16 | 24 |
| Within groups | 6 | 9 | 0.6667 |  |
| Total | 38 | 11 |  |  |

F = MSB / MSW = 16 / 0.6667 = **24**. Critical F(2, 9) at α = 0.05: 4.256. **p-value** = 0.0002.

**Decision.** Reject H₀: at least one group mean differs.
<!-- /engine-out -->

<!-- explore: id=f-dist title="The F distribution and the ANOVA decision"
in: F = 4 [0..15 step 0.1] "your F"; k = 3 [2..8 step 1] "groups k"; N = 12 [4..60 step 1] "observations N"
let: d1 = k - 1; d2 = N - k
out: p = 1 - f_cdf(F, d1, d2) "p-value" fmt=.4f; crit = f_inv(0.95, d1, d2) "critical F at 5%" fmt=.3f
plot: curve f_pdf(x,d1,d2) x=0.01..10 shade="x>=F" mark=F label="F(k − 1, N − k)"
axis: xlabel="F" ylabel="density"
check: crit tol=0.01
-->

![The F distribution and the ANOVA decision](fig/04-regression/f-dist.x.svg)

*Figure: The F distribution and the ANOVA decision. With your F = 4, groups k = 3, observations N = 12: p-value = 0.0572; critical F at 5% = 4.256.*

### In Python (lab assignment 4)

<!-- code: id=reg -->
```python
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy import stats
hours = np.array([2, 3, 4, 5, 6, 7, 8, 9])
att = np.array([60, 72, 75, 70, 85, 88, 90, 95])
marks = np.array([45, 50, 58, 55, 66, 70, 74, 82])
simple = LinearRegression().fit(hours.reshape(-1, 1), marks)
print("simple: b0 =", round(simple.intercept_, 4), " b1 =", round(simple.coef_[0], 4))
both = LinearRegression().fit(np.c_[hours, att], marks)
print("multiple: b0 =", round(both.intercept_, 4), " b =", np.round(both.coef_, 4))
print("ANOVA F =", round(stats.f_oneway([4, 5, 6, 5], [6, 7, 8, 7], [9, 8, 10, 9]).statistic, 3))
```
```text
simple: b0 = 34.6071  b1 = 5.0714
multiple: b0 = 9.5413  b = [2.918 0.465]
ANOVA F = 24.0
```

### What goes wrong

**Interpreting a multiple-regression coefficient as the simple slope**: with attendance in the model, the hours coefficient is the effect of hours *at fixed attendance*, which can be much smaller. **Many t-tests instead of ANOVA** inflates false alarms. **ANOVA says "some mean differs", not which**: a post-hoc test (Tukey) answers that. **Unequal spreads**: ANOVA assumes similar variances in every group; check the group variances first.

**Check yourself**

<!-- q: idea=anova type=apply mirrors=w-anova -->
1. An ANOVA has k = 4 groups and N = 24 observations, SSB = 60 and SSW = 100. Find F and the decision at 5% (critical F(3, 20) = 3.10).

<details>
<summary>Answer</summary>

MSB = 60/3 = 20; MSW = 100/20 = 5; F = 4.0 > 3.10: reject H₀; at least one group mean differs.

</details>

<!-- q: idea=multiple-regression type=explain wrong="a multiple regression coefficient equals the simple regression slope" -->
2. Why does the coefficient of hours change when attendance is added to the model?

<details>
<summary>Answer</summary>

Hours and attendance are correlated; alone, the hours slope also carries part of attendance's effect. In the multiple model each coefficient is the effect holding the other input fixed.

</details>

<!-- q: idea=multiple-regression type=recall -->
3. Write the normal equations in matrix form and say what the column of 1s in X is for.

<details>
<summary>Answer</summary>

$X^\top X\hat\beta = X^\top y$, so $\hat\beta = (X^\top X)^{-1}X^\top y$. The column of 1s gives the intercept $b_0$.

</details>

## 4.3 Practice

<!-- q: idea=simple-regression type=build mirrors=w-ols -->
**Task 1 (build).** Derive the two normal equations of simple regression from $S(b_0, b_1) = \sum (y_i - b_0 - b_1 x_i)^2$, then solve them for $b_1$ and $b_0$. Compare your steps with the stepper.

<!-- checklist: id=derive-ols -->
- [ ] Both partial derivatives, with the chain rule's −1 and −xᵢ.
- [ ] Both set to zero.
- [ ] Σy = nb₀ + b₁Σx and Σxy = b₀Σx + b₁Σx².
- [ ] b₁ = (nΣxy − ΣxΣy)/(nΣx² − (Σx)²); b₀ = ȳ − b₁x̄.

<details>
<summary>Answer</summary>

∂S/∂b₀ = −2Σ(y − b₀ − b₁x) = 0 and ∂S/∂b₁ = −2Σx(y − b₀ − b₁x) = 0 give the normal equations; eliminating b₀ gives b₁, and dividing the first by n gives b₀ = ȳ − b₁x̄.

</details>

<!-- q: idea=correlation type=apply mirrors=w-ols -->
**Task 2.** Ranks of six students in Maths and Physics: (1, 2), (2, 1), (3, 4), (4, 3), (5, 6), (6, 5). Find Spearman's ρ.

<details>
<summary>Answer</summary>

Every d = ±1, Σd² = 6; ρ = 1 − 6×6/(6×35) = 1 − 36/210 = **0.829**.

</details>

<!-- q: idea=anova type=apply unseen="fertiliser" mirrors=w-anova -->
**Task 3 (unseen).** Crop yields (kg per plot) under three fertilisers: P: 20, 22, 21; Q: 25, 24, 26; R: 20, 19, 21. Build the ANOVA table and decide at 5% (critical F(2, 6) = 5.14).

<details>
<summary>Answer</summary>

Means 21, 25, 20; grand mean 22. SSB = 3(1 + 9 + 4) = 42; SSW = 2 + 2 + 2 = 6. MSB = 21, MSW = 1, F = 21 > 5.14: reject H₀; the fertilisers differ (Q is best).

</details>

<!-- q: idea=simple-regression type=apply mirrors=w-ols -->
**Task (code).** Write a Python program that computes b₁ and b₀ for the class of eight from the column sums (the table formula, no library) and prints them rounded to 4 places. Run it and compare with the hand working.

<details>
<summary>Answer</summary>

<!-- code: id=ch4-ols check="python3 ch4-ols.py" -->
```python
x = [2, 3, 4, 5, 6, 7, 8, 9]
y = [45, 50, 58, 55, 66, 70, 74, 82]
n = len(x)
sx, sy = sum(x), sum(y)
sxy = sum(a * b for a, b in zip(x, y))
sxx = sum(a * a for a in x)
b1 = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
b0 = sy / n - b1 * sx / n
print("b1", round(b1, 4))
print("b0", round(b0, 4))
```
```text
b1 5.0714
b0 34.6071
```

</details>

