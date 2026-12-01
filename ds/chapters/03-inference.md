# Chapter 3: Inference: hypothesis tests

<!-- contents -->
- [3.1 The logic of a test](#31-the-logic-of-a-test)
- [3.2 t-tests, chi-square and permutation tests](#32-t-tests-chi-square-and-permutation-tests)
- [3.3 Practice](#33-practice)
<!-- /contents -->

## 3.1 The logic of a test

### A claim, and some data

The coaching centre near campus claims its students average 70 in the end-semester exam. Eight of its students, asked at random, averaged 72. Does that support the claim, contradict it, or say nothing? A **hypothesis test** answers that question with a number, and the reasoning behind it is the same for every test in this chapter.

<!-- define: id=hypothesis-test official="Hypothesis test" aka="significance test, null hypothesis, alternative hypothesis, H0, H1" symbol="H₀, H₁" -->
> **Hypothesis test** · a procedure that decides whether data are surprising enough to reject a default claim, the **null hypothesis** H₀, in favour of an **alternative** H₁.
>
> **Background.** The steps are always: state H₀ and H₁; choose the **significance level** α (usually 0.05); compute a **test statistic** that measures how far the data are from what H₀ predicts; find the **p-value** (or compare with a **critical value**); decide. A test is **two-tailed** when H₁ says "different" (≠) and **one-tailed** when it says "greater" or "less".
>
> **Example.** H₀: μ = 70; H₁: μ ≠ 70; α = 0.05. The data give t = 0.94 and p = 0.38 > 0.05: do not reject H₀.
>
> **Not to be confused with.** Proving H₀: failing to reject H₀ means the data are consistent with it, not that it is true.
>
> **Used for.** Every question of Module 2 and lab 3.

<!-- remember: id=test-steps kind=sequence hook="Happy Students Calculate Probabilities Daily" -->
> **Remember: the five steps of every hypothesis test** · *Happy Students Calculate Probabilities Daily*
>
> 1. **H**ypotheses: H₀ (no effect, the claim) and H₁ (the alternative), one- or two-tailed
> 2. **S**ignificance level α, chosen before looking
> 3. **C**ompute the test statistic from the data
> 4. **P**-value (or the critical value) from the statistic's distribution
> 5. **D**ecide: reject H₀ if p ≤ α, and say what that means in words

### The p-value: what it is, and what it is not

<!-- define: id=p-value official="p-value" aka="p value, significance level, alpha, critical value" symbol="p" -->
> **p-value** · the probability, *if H₀ were true*, of getting a test statistic at least as extreme as the one observed.
>
> **Background.** A small p-value means the data would be rare under H₀, so we doubt H₀. **α** is the threshold fixed in advance: reject when p ≤ α. Equivalently, reject when the statistic falls beyond the **critical value** that cuts off area α in the tail(s).
>
> **Example.** p = 0.03 says: if the true mean were 70, a sample this far from 70 would turn up only 3 times in 100.
>
> **Not to be confused with.** The probability that H₀ is true. The p-value is computed *assuming* H₀, so it cannot be the probability of H₀ (that is a Bayesian question, chapter 9).
>
> **Used for.** Every decision in this chapter and in regression output.

Drag the statistic and watch the p-value: it is the shaded tail area under the curve H₀ predicts.

<!-- explore: id=pval title="The p-value is a tail area under H₀"
in: z = 1.5 [-4..4 step 0.05] "test statistic z"; alpha = 0.05 [0.001..0.2 step 0.001] "α"
out: p = 2*(1 - normal_cdf(abs(z))) "two-tailed p-value" fmt=.4f; crit = normal_inv(1 - alpha/2) "critical value" fmt=.3f; rej = abs(z) >= crit ? 1 : 0 "reject H₀? (1 = yes)"
plot: curve normal_pdf(x) x=-4..4 shade="abs(x)>=abs(z)" mark=z label="the statistic's distribution if H₀ is true"
plot: vline crit cls=red
plot: vline -crit cls=red
axis: xlabel="z" ylabel="density"
check: p tol=0.002
-->

![The p-value is a tail area under H₀](fig/03-inference/pval.x.svg)

*Figure: The p-value is a tail area under H₀. With test statistic z = 1.5, α = 0.05: two-tailed p-value = 0.1336; critical value = 1.960; reject H₀? (1 = yes) = 0.*

<!-- define: id=type-errors official="Type I and type II errors" aka="type I error, type II error, power, false positive, false negative" -->
> **Type I and type II errors** · a **type I error** rejects a true H₀ (a false alarm); a **type II error** keeps a false H₀ (a missed effect).
>
> **Background.** P(type I) = α, which we choose. P(type II) = β depends on the true effect and the sample size; **power** = 1 − β, the chance of detecting a real effect. Lowering α raises β: for a fixed sample you cannot shrink both. Only more data does.
>
> **Example.** A drug test declares a useless drug effective: type I. It misses a drug that works: type II.
>
> **Not to be confused with.** The false positives of a classifier (chapter 6), which are the same idea counted over many predictions.
>
> **Used for.** Choosing α and sample size; the 5-mark "explain type I and type II errors" question.

| | H₀ is true | H₀ is false |
|---|---|---|
| **Reject H₀** | type I error (probability α) | correct (power, 1 − β) |
| **Do not reject** | correct | type II error (probability β) |

<!-- remember: id=errors kind=pairs hook="Alarm, Miss" -->
> **Remember: the two errors** · *Alarm, Miss*
>
> - **Type I** — false alarm: reject a true H₀; probability α
> - **Type II** — miss: keep a false H₀; probability β; power = 1 − β

<!-- worked: id=w-ztest type=numerical -->
**Worked: a z-test, every step.** *Q. A bulb maker claims a mean life of 1000 hours, σ = 80. A sample of 36 bulbs averages 975 hours. Test at α = 0.05 whether the mean is below the claim.*

**Answer layout.**

```text
Hypotheses with the tail (1) → statistic with the numbers substituted (1) → critical value or p-value (1) → decision (1) → meaning in words (1).
```

<!-- engine: stats do=z-test xbar=975 sigma=80 n=36 mu0=1000 alt=left -->

<!-- engine-out: engine-85 (made by scripts/us_engine.py; do not edit) -->


**Hypotheses.** H₀: μ = 1000; H₁: μ < 1000 (one-tailed), α = 0.05.

**Statistic.** z = (x̄ − μ₀) / (σ / √n) = (975 − 1000) / (80 / √36) = -25 / 13.3333 = **-1.875**.

**Critical value.** z at α = 0.05 (left): 1.645. **p-value** = 0.0304.

**Decision.** z = -1.875 < −1.6449, and p = 0.0304 ≤ α = 0.05: reject H₀.
<!-- /engine-out -->

In words: the sample is unusually short-lived if the claim were true; there is evidence the mean life is below 1000 hours.

### What goes wrong

**Choosing the tail after seeing the data** doubles your type I error: decide one- or two-tailed from the question's wording ("different" or "below"). **"Accepting" H₀**: write "do not reject". **Reading p = 0.04 as "a 4% chance H₀ is true"**: it is the chance of such data if H₀ were true. **Significant is not important**: with a huge sample, a difference of 0.1 marks can be "significant" and meaningless; report the size of the effect too.

**Check yourself**

<!-- q: idea=p-value type=explain wrong="the p-value is the probability that H0 is true" -->
1. A friend says "p = 0.02, so there is a 2% chance the null hypothesis is true." Correct the sentence.

<details>
<summary>Answer</summary>

If H₀ were true, data at least this extreme would occur with probability 0.02. The p-value assumes H₀; it is not the probability of H₀.

</details>

<!-- q: idea=type-errors type=decide mirrors=w-ztest -->
2. A spam filter tests H₀: "this email is genuine". Which error is it when a genuine email goes to spam, and which can you shrink by lowering α?

<details>
<summary>Answer</summary>

Rejecting a true H₀: a type I error. Lowering α makes type I errors rarer, at the cost of more type II errors (more spam gets through).

</details>

<!-- q: idea=hypothesis-test type=recall -->
3. From *Happy Students Calculate Probabilities Daily*, the five steps of a test.

<details>
<summary>Answer</summary>

Hypotheses; Significance level; Compute the statistic; P-value or critical value; Decide (and say it in words).

</details>

## 3.2 t-tests, chi-square and permutation tests

### When σ is unknown: the t-test

The z-test needs the population σ, which you almost never know. Replace it by the sample's $s$ and the statistic no longer follows the normal: it follows **Student's t distribution** with $n - 1$ degrees of freedom, which has heavier tails, because $s$ itself wobbles from sample to sample. With large $n$, t and z agree.

<!-- define: id=t-test official="t-test" aka="t test, Student's t, one-sample t-test, two-sample t-test, paired t-test, degrees of freedom" symbol="t" -->
> **t-test** · a test about means when σ is estimated by $s$: the statistic $t = \frac{\text{difference}}{\text{its standard error}}$ follows a t distribution.
>
> **Background.** **One-sample**: $t = \frac{\bar x - \mu_0}{s/\sqrt n}$, df = n − 1. **Two-sample** (independent groups, equal variances): the pooled variance $s_p^2 = \frac{(n_1 - 1)s_1^2 + (n_2 - 1)s_2^2}{n_1 + n_2 - 2}$, $t = \frac{\bar x_1 - \bar x_2}{s_p\sqrt{1/n_1 + 1/n_2}}$, df = n₁ + n₂ − 2 (Welch's version drops the equal-variance assumption). **Paired** (the same subjects twice): a one-sample t on the differences.
>
> **Example.** Hours of the class of eight against a claimed 4: t = (5.5 − 4)/(2.449/√8) = 1.732, df = 7, p = 0.127.
>
> **Not to be confused with.** The z-test, which uses the known σ and the normal curve.
>
> **Used for.** Comparing means: Module 2 and lab 3.

<!-- formula: id=t-one-f explore=t-one -->
> **Formula: one-sample t statistic**
>
> $$t = \frac{\bar x - \mu_0}{s/\sqrt{n}}, \qquad \text{df} = n - 1$$
>
> - $\bar x$: the sample mean; $\mu_0$: the mean H₀ claims
> - $s/\sqrt{n}$: the **standard error** of the mean
>
> **When.** Testing a claimed mean when σ is unknown.

<!-- explore: id=t-one title="One-sample t-test: plug in a sample"
in: xbar = 72 [40..100 step 0.5] "sample mean x̄"; mu0 = 70 [40..100 step 0.5] "claimed mean μ₀"; s = 6 [0.5..30 step 0.5] "sample sd s"; n = 8 [2..100 step 1] "sample size n"
let: se = s/sqrt(n); t = (xbar - mu0)/se
out: se "standard error" fmt=.4f; t "t statistic" fmt=.3f; p = 2*(1 - t_cdf(abs(t), n-1)) "two-tailed p-value" fmt=.4f; crit = t_inv(0.975, n-1) "critical t at α = 0.05" fmt=.3f
plot: curve t_pdf(x,n-1) x=-5..5 shade="abs(x)>=abs(t)" mark=t label="t with n − 1 df"
plot: curve normal_pdf(x) x=-5..5 cls=dash label="normal, for comparison"
axis: xlabel="t" ylabel="density"
check: t tol=0.01; p tol=0.002
-->

![One-sample t-test: plug in a sample](fig/03-inference/t-one.x.svg)

*Figure: One-sample t-test: plug in a sample. With sample mean x̄ = 72, claimed mean μ₀ = 70, sample sd s = 6, sample size n = 8: standard error = 2.1213; t statistic = 0.943; two-tailed p-value = 0.3772; critical t at α = 0.05 = 2.365.*

<!-- worked: id=w-ttwo type=numerical -->
**Worked: a two-sample t-test.** *Q. Marks of two sections: A: 12, 15, 14, 10, 13; B: 18, 16, 17, 15, 19. Test at 5% whether the means differ.*

**Answer layout.**

```text
Table of n, mean, variance per group (1) → H₀, H₁ (1) → pooled variance and SE (1) → t with df (1) → p or critical value, decision (1).
```

<!-- engine: stats do=t-two
A, B
12, 18
15, 16
14, 17
10, 15
13, 19
-->

<!-- engine-out: engine-174 (made by scripts/us_engine.py; do not edit) -->
| Group | n | Mean | Variance s² |
|---|---|---|---|
| A | 5 | 12.8 | 3.7 |
| B | 5 | 17 | 2.5 |

**Hypotheses.** H₀: μ₁ = μ₂; H₁: μ₁ ≠ μ₂, α = 0.05.

Pooled variance: s²ₚ = ((n₁ − 1)s₁² + (n₂ − 1)s₂²) / (n₁ + n₂ − 2) = (4×3.7 + 4×2.5) / 8 = 3.1; SE = √(s²ₚ(1/n₁ + 1/n₂)) = 1.1136; df = 8.

**Statistic.** t = (x̄₁ − x̄₂) / SE = (12.8 − 17) / 1.1136 = **-3.772**.

**Critical value** 2.306; **p-value** = 0.0055.

**Decision.** |t| = 3.7717 > 2.306, and p = 0.0055 ≤ α = 0.05: reject H₀.
<!-- /engine-out -->

### Counts in categories: the chi-square test

Is passing the course independent of attending the extra classes? The data are counts in a table, not means, and the test compares the counts you **observed** with those you would **expect** if the two variables were unrelated.

<!-- define: id=chi-square-test official="Chi-square test of independence" aka="chi-square, χ², contingency table, expected frequency" symbol="χ²" -->
> **Chi-square test of independence** · a test of whether two categorical variables are related, from a table of counts: $\chi^2 = \sum \frac{(O - E)^2}{E}$ with $E = \frac{\text{row total} \times \text{column total}}{N}$.
>
> **Background.** Under H₀ (independence) $\chi^2$ follows a chi-square distribution with $(r - 1)(c - 1)$ degrees of freedom. Large values mean the observed counts are far from independence. The approximation needs every expected count to be at least about 5.
>
> **Example.** 2×2 table of attended/not × passed/failed: df = 1; critical value at 5% is 3.841.
>
> **Not to be confused with.** The chi-square goodness-of-fit test (one variable against a claimed distribution), which uses the same statistic with df = categories − 1.
>
> **Used for.** Categorical data: Module 2, lab 3.

<!-- worked: id=w-chi type=numerical -->
**Worked: chi-square, cell by cell.** *Q. Of 100 students, those who attended extra classes: 30 passed, 10 failed; those who did not: 35 passed, 25 failed. Is passing independent of attending (α = 0.05)?*

**Answer layout.**

```text
Observed table with totals (1) → expected counts (1) → (O − E)²/E for each cell (1) → χ², df, critical value (1) → decision in words (1).
```

<!-- engine: stats do=chi2 steps=chi-cells
attendance, passed, failed
attended, 30, 10
did not, 35, 25
-->

<!-- engine-out: chi-cells (made by scripts/us_engine.py; do not edit) -->
**Observed.**

|  | passed | failed | Row total |
|---|---|---|---|
| attended | 30 | 10 | 40 |
| did not | 35 | 25 | 60 |
| **Column total** | **65** | **35** | **100** |

**Expected** E = (row total × column total) / N.

|  | passed | failed |
|---|---|---|
| attended | 26 | 14 |
| did not | 39 | 21 |

| Cell (row, column) | O | E | (O − E)²/E |
|---|---|---|---|
| attended, passed | 30 | 26 | 0.6154 |
| attended, failed | 10 | 14 | 1.1429 |
| did not, passed | 35 | 39 | 0.4103 |
| did not, failed | 25 | 21 | 0.7619 |
| **Σ** |  |  | **2.9304** |

**Statistic.** χ² = Σ(O − E)²/E = **2.93**, df = (r − 1)(c − 1) = 1. Critical χ²(1) at α = 0.05: 3.841. **p-value** = 0.0869.

**Decision.** χ² ≤ 3.841: do not reject H₀; no evidence of association.

![Animation in 4 steps: Expected counts, cell by cell. It starts with passed for attended and ends with failed for did not: E = 60 × 35 / 100 = 21: the count we would expect if the variables were independent.](fig/03-inference/chi-cells.gif)
<!-- /engine-out -->

### When you do not trust the formulas: the permutation test

<!-- define: id=permutation-test official="Permutation test" aka="randomisation test, randomization test, permutation" -->
> **Permutation test** · a test that builds the statistic's distribution under H₀ by shuffling the group labels, instead of assuming a t or χ² curve.
>
> **Background.** If the label (section A or B) does not matter, every way of re-dividing the pooled values is equally likely. Compute the statistic for each re-division (or for thousands of random shuffles); the p-value is the fraction at least as extreme as the observed one. It needs no normality and works for any statistic.
>
> **Example.** For the two sections above there are $\binom{10}{5} = 252$ splits; few give a difference as large as the observed −4.2.
>
> **Not to be confused with.** The bootstrap, which resamples *with replacement* to estimate uncertainty.
>
> **Used for.** Lab 3 ("permutation and randomisation tests") and any small or odd-shaped sample.

<!-- engine: stats do=permutation
A, B
12, 18
15, 16
14, 17
10, 15
13, 19
-->

<!-- engine-out: engine-232 (made by scripts/us_engine.py; do not edit) -->
Observed difference of means: 12.8 − 17 = **-4.2**. If the labels did not matter, any split is as likely. We tried all 252 ways to split the 10 values into groups of 5 and 5: 4 of 252 gave a difference at least as large in size, so the two-sided **p-value = 0.0159**.
<!-- /engine-out -->

### In Python (lab assignment 3)

<!-- code: id=tests -->
```python
from scipy import stats
a, b = [12, 15, 14, 10, 13], [18, 16, 17, 15, 19]
t = stats.ttest_ind(a, b)
print("two-sample t =", round(t.statistic, 3), " p =", round(t.pvalue, 4))
chi, p, df, expected = stats.chi2_contingency([[30, 10], [35, 25]], correction=False)
print("chi-square =", round(chi, 3), " df =", df, " p =", round(p, 4))
```
```text
two-sample t = -3.772  p = 0.0055
chi-square = 2.93  df = 1  p = 0.0869
```

The numbers match the hand working above: scipy and the book's engine compute the same thing.

### What goes wrong

**Two-sample when the data are paired**: before-and-after marks of the same students need the paired test; treating them as independent wastes the pairing and usually misses the effect. **Chi-square on percentages**: the test needs counts. **Expected counts below 5**: merge categories or use Fisher's exact test. **Yates' correction**: textbooks sometimes subtract 0.5 from |O − E| in a 2×2 table; scipy does it by default (`correction=True`), the engine above does not. Say which you use.

**Check yourself**

<!-- q: idea=t-test type=apply mirrors=w-ttwo -->
1. Ten students' marks before and after a revision camp have mean difference 4.2 and sd of differences 3.0. Is the camp effective (α = 0.05, one-tailed)?

<details>
<summary>Answer</summary>

Paired t = 4.2 / (3.0/√10) = 4.43, df = 9; one-tailed critical t₉ = 1.833. 4.43 > 1.833: reject H₀; the camp raised marks.

</details>

<!-- q: idea=chi-square-test type=apply mirrors=w-chi -->
2. In a 3×4 contingency table, how many degrees of freedom does the chi-square test have?

<details>
<summary>Answer</summary>

(3 − 1)(4 − 1) = 6.

</details>

<!-- q: idea=permutation-test type=explain wrong="a permutation test assumes the data are normal" -->
3. What assumption does a permutation test drop, and what does it keep?

<details>
<summary>Answer</summary>

It drops the assumption that the statistic follows a known curve (normality). It keeps exchangeability: under H₀ the labels are interchangeable.

</details>

## 3.3 Practice

<!-- q: idea=hypothesis-test type=build mirrors=w-ztest -->
**Task 1 (build).** Write a complete answer, in the five-step layout, to: "A sample of 16 students has mean study time 3.4 hours/day with s = 0.8. Test the claim that the mean is 3 hours (α = 0.05)." Check it with the t-test explore.

<!-- checklist: id=t-answer -->
- [ ] H₀: μ = 3, H₁: μ ≠ 3, two-tailed, α = 0.05.
- [ ] t = (3.4 − 3)/(0.8/4) = 2.0, df = 15.
- [ ] Critical t₁₅ = 2.131 (or p = 0.064).
- [ ] Decision: do not reject H₀, in words.

<details>
<summary>Answer</summary>

t = 0.4/0.2 = 2.0 on 15 df; p ≈ 0.064 > 0.05 (|t| < 2.131): do not reject H₀. The data are consistent with a mean of 3 hours.

</details>

<!-- q: idea=chi-square-test type=apply mirrors=w-chi -->
**Task 2.** 60 men and 40 women were asked whether they prefer online classes: 36 men and 16 women said yes. Test for independence at 5%.

<details>
<summary>Answer</summary>

Expected yes: men 52×60/100 = 31.2, women 20.8; no: men 28.8, women 19.2. χ² = (4.8²)(1/31.2 + 1/20.8 + 1/28.8 + 1/19.2) = 23.04 × 0.1667 = 3.85 > 3.841 (df 1): just reject H₀ at 5%; preference is associated with gender (p ≈ 0.0497).

</details>

<!-- q: idea=type-errors type=apply unseen="covid-test" mirrors=w-ztest -->
**Task 3 (unseen).** A rapid test screens airport passengers for an infection; H₀: "the passenger is not infected". The health ministry wants to miss almost no infected traveller; the airline wants few healthy passengers quarantined. (a) Which error does each side fear? (b) Which way would each push α? (c) What lowers both errors at once?

<details>
<summary>Answer</summary>

(a) Ministry: type II (missing an infected passenger); airline: type I (quarantining a healthy one). (b) The ministry wants a larger α (reject H₀ more readily), the airline a smaller α. (c) A more accurate test, or more information per person (a second test): more data lowers both.

</details>

<!-- q: idea=t-test type=apply mirrors=w-ttwo -->
**Task (code).** Write a Python program that computes the one-sample t statistic of the hours 2 to 9 against μ₀ = 4 by the formula (no scipy), and prints it rounded to 3 places with its degrees of freedom. Run it and compare with the hand working.

<details>
<summary>Answer</summary>

<!-- code: id=ch3-ttest check="python3 ch3-ttest.py" -->
```python
hours = [2, 3, 4, 5, 6, 7, 8, 9]
n = len(hours)
mean = sum(hours) / n
s = (sum((h - mean) ** 2 for h in hours) / (n - 1)) ** 0.5
t = (mean - 4) / (s / n ** 0.5)
print("t", round(t, 3), "df", n - 1)
```
```text
t 1.732 df 7
```

</details>

