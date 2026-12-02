# Chapter 2: Describing data and distributions

<!-- contents -->
- [2.1 Centre and spread](#21-centre-and-spread)
- [2.2 Distributions: binomial, Poisson, normal](#22-distributions-binomial-poisson-normal)
- [2.3 Practice](#23-practice)
<!-- /contents -->

## 2.1 Centre and spread

### Two numbers that summarise a column

Before modelling anything, a data scientist asks two questions of each column: *where is its centre* and *how spread out is it*. For the marks of the class of eight ([[ex:class8]]) the answer is "about 62, give or take 13". This section makes both halves of that sentence exact, and shows what each measure hides.

<!-- define: id=mean-median-mode official="Measures of central tendency" aka="central tendency, median, mode" -->
> **Measures of central tendency** · the mean (the balance point, $\bar x = \sum x_i / n$), the median (the middle value when sorted) and the mode (the most frequent value).
>
> **Background.** The median ignores how far the extremes are, so it resists **outliers**: one topper's 100 moves the mean but not the median. For a symmetric distribution the three coincide; in a **right-skewed** one (a long tail of large values, like incomes) mean > median > mode.
>
> **Example.** Marks 45, 50, 55, 58, 66, 70, 74, 82: mean 62.5, median (58 + 66)/2 = 62, no mode (no value repeats).
>
> **Not to be confused with.** The mid-range (min + max)/2, which uses only two values.
>
> **Used for.** Every summary, and the centre of every test in chapter 3.

<!-- define: id=variance official="Variance and standard deviation" aka="variance, standard deviation, sd, spread" symbol="s², s" -->
> **Variance and standard deviation** · the variance is the average squared deviation from the mean; the standard deviation is its square root, back in the data's own units.
>
> **Background.** The **sample** variance divides by $n - 1$: $s^2 = \sum (x_i - \bar x)^2 / (n - 1)$. The **population** variance divides by $n$: $\sigma^2 = \sum (x_i - \mu)^2 / N$. Dividing by $n - 1$ corrects for the fact that the sample mean sits closer to its own data than the true mean does (**Bessel's correction**), so $s^2$ is unbiased.
>
> **Example.** For hours 2 to 9, $\sum (x_i - 5.5)^2 = 42$, so $s^2 = 42/7 = 6$ and $s = 2.449$ hours.
>
> **Not to be confused with.** The range (max − min), which uses only the two extremes.
>
> **Used for.** z-scores (§2.2), every test statistic (chapter 3), R² (§4.1).

<!-- formula: id=svar explore=spread -->
> **Formula: sample variance**
>
> $$s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar x)^2$$
>
> - $s^2$: the sample variance; $s = \sqrt{s^2}$ the standard deviation
> - $n - 1$: the degrees of freedom left after estimating $\bar x$ (§3.2)
>
> **When.** Spread of a sample; divide by $n$ instead for a whole population.

Watch what an outlier does: move the last mark from 82 up to 100 and compare the mean with the median, and the standard deviation with the IQR. (§2.1)

<!-- explore: id=spread title="What one outlier does to centre and spread"
in: top = 82 [60..100 step 1] "the highest mark"
let: v = [45, 50, 55, 58, 66, 70, 74, top]
out: m = mean(v) "mean" fmt=.2f; md = median(v) "median" fmt=.2f; s = sd(v) "standard deviation" fmt=.2f; q = iqr(v) "interquartile range, numpy rule (§2.1)" fmt=.2f
plot: box v
axis: xlabel="marks"
check: m tol=0.01; s tol=0.01
-->

![What one outlier does to centre and spread](fig/02-describe/spread.x.svg)

*Figure: What one outlier does to centre and spread. With the highest mark = 82: mean = 62.50; median = 62.00; standard deviation = 12.65; interquartile range, numpy rule (§2.1) = 17.25.*

### Quartiles and the box plot

<!-- define: id=quartiles official="Quartiles and interquartile range" aka="quartile, IQR, interquartile range, box plot, five-number summary" -->
> **Quartiles and interquartile range** · Q₁, Q₂ (the median) and Q₃ cut the sorted data into four equal parts; IQR = Q₃ − Q₁ is the spread of the middle half.
>
> **Background.** Indian textbooks (N G Das) take Q₁ as the $\frac{n+1}{4}$-th value and Q₃ as the $\frac{3(n+1)}{4}$-th, interpolating between neighbours; numpy and pandas use a slightly different position, $1 + (n-1)p$. Both are correct conventions: in an exam, use the textbook's and name it. A **box plot** draws the **five-number summary** (min, Q₁, median, Q₃, max); points beyond $1.5 \times$ IQR from the box are drawn as **outliers**.
>
> **Example.** For the eight marks, the 2.25th value is Q₁ = 50 + 0.25×(55 − 50) = 51.25.
>
> **Not to be confused with.** Percentiles in general: Q₁ is the 25th percentile.
>
> **Used for.** Robust spread, outlier detection, and the box plot in lab 2.

<!-- remember: id=five-num kind=sequence hook="My Quiet Mouse Quietly Munches" -->
> **Remember: the five-number summary, low to high** · *My Quiet Mouse Quietly Munches*
>
> 1. **M**inimum
> 2. **Q**₁, the lower quartile
> 3. **M**edian
> 4. **Q**₃, the upper quartile
> 5. **M**aximum

### The whole calculation, as the exam wants it

<!-- worked: id=w-describe type=numerical -->
**Worked: descriptive statistics by hand.** *Q. For the marks 45, 50, 58, 55, 66, 70, 74, 82, find the mean, median, mode, range, variance, standard deviation and quartiles.*

**Answer layout.**

```text
Deviation table with totals (2) → mean, median, mode, range (1) → s² and s, naming n − 1 (1) → quartiles with the position rule (1).
```

<!-- engine: stats do=describe steps=describe-marks
marks
45
50
58
55
66
70
74
82
-->

<!-- engine-out: describe-marks (made by scripts/us_engine.py; do not edit) -->
| i | xᵢ | xᵢ − x̄ | (xᵢ − x̄)² |
|---|---|---|---|
| 1 | 45 | -17.5 | 306.25 |
| 2 | 50 | -12.5 | 156.25 |
| 3 | 58 | -4.5 | 20.25 |
| 4 | 55 | -7.5 | 56.25 |
| 5 | 66 | 3.5 | 12.25 |
| 6 | 70 | 7.5 | 56.25 |
| 7 | 74 | 11.5 | 132.25 |
| 8 | 82 | 19.5 | 380.25 |
| **Σ** | **500** | **0** | **1120** |

- Mean: x̄ = Σx / n = 500 / 8 = **62.5**
- Median: sorted 45, 50, 55, 58, 66, 70, 74, 82; the mean of the two middle values = **62**
- Mode: **none (no value repeats)**
- Range: 82 − 45 = **37**
- Sample variance: s² = Σ(x − x̄)² / (n − 1) = 1120 / 7 = **160**; s = **12.6491**
- Population variance: σ² = 1120 / 8 = **140**; σ = **11.8322**
- Quartiles (the (n + 1)p-th value): Q₁ = **51.25**, Q₂ = 62, Q₃ = **73**; IQR = Q₃ − Q₁ = **21.75**
- Coefficient of variation: s / x̄ × 100 = **20.24%**

![Animation in 16 steps: Deviations from the mean, row by row. It starts with x − x̄ for 1 and ends with (x − x̄)² for 8: Row 8: square the deviation; squares cannot cancel out.](fig/02-describe/describe-marks.gif)
<!-- /engine-out -->

### Grouped data

Exam questions often give a frequency table instead of raw values. Each class is represented by its mid-point, and the formulas become weighted (§1.1).

<!-- formula: id=grouped-median -->
> **Formula: median of grouped data**
>
> $$\text{Median} = L + \frac{N/2 - c}{f} \times h$$
>
> - $L$: the lower limit of the median class (the first class whose cumulative frequency reaches $N/2$)
> - $c$: the cumulative frequency before it; $f$: its frequency; $h$: the class width
>
> **When.** Data given as classes and frequencies.

<!-- worked: id=w-freq type=numerical -->
**Worked: mean, median and mode of grouped data.** *Q. Marks of 40 students: 0–20: 4, 20–40: 8, 40–60: 14, 60–80: 10, 80–100: 4.*

**Answer layout.**

```text
Table: class, f, mid-point, fx, cumulative f (2) → mean = Σfx/N (1) → median class and formula (1) → modal class and formula (1).
```

<!-- engine: stats do=freq
class, f
0-20, 4
20-40, 8
40-60, 14
60-80, 10
80-100, 4
-->

<!-- engine-out: engine-123 (made by scripts/us_engine.py; do not edit) -->
| Class | f | Mid-point x | fx | Cumulative f |
|---|---|---|---|---|
| 0–20 | 4 | 10 | 40 | 4 |
| 20–40 | 8 | 30 | 240 | 12 |
| 40–60 | 14 | 50 | 700 | 26 |
| 60–80 | 10 | 70 | 700 | 36 |
| 80–100 | 4 | 90 | 360 | 40 |
| **Σ** | **40** |  | **2040** |  |

- Mean: x̄ = Σfx / N = 2040 / 40 = **51**
- Median class: the first whose cumulative f reaches N/2 = 20: 40–60. Median = L + (N/2 − c)/f × h = 40 + (20 − 12) / 14 × 20 = **51.4286**
- Modal class: the largest f, 40–60. Mode = L + (f₁ − f₀)/(2f₁ − f₀ − f₂) × h = 40 + (14 − 8) / (2×14 − 8 − 10) × 20 = **52**
<!-- /engine-out -->

### In Python (lab assignment 2)

<!-- code: id=describe -->
```python
import pandas as pd
marks = pd.Series([45, 50, 58, 55, 66, 70, 74, 82])
print("mean", marks.mean(), " median", marks.median())
print("sample sd", round(marks.std(), 4), " (pandas divides by n - 1)")
print("quartiles (numpy rule)", marks.quantile([0.25, 0.75]).tolist())
print("IQR", marks.quantile(0.75) - marks.quantile(0.25))
```
```text
mean 62.5  median 62.0
sample sd 12.6491  (pandas divides by n - 1)
quartiles (numpy rule) [53.75, 71.0]
IQR 17.25
```

Notice the quartiles differ from the textbook's: pandas uses the $1 + (n-1)p$ position. Say which rule you use.

### What goes wrong

**Dividing by n for a sample**: the exam's "variance of the sample" means $n - 1$; pandas' `.std()` uses $n - 1$, numpy's `np.std` uses $n$ unless you pass `ddof=1`. **Reporting the mean of skewed data** as "typical": the mean salary of a startup with one founder is misleading; give the median. **A mode that is not there**: when no value repeats, say "no mode", do not pick one.

**Check yourself**

<!-- q: idea=variance type=recall -->
1. Why does the sample variance divide by $n - 1$ and not $n$?

<details>
<summary>Answer</summary>

The deviations are measured from the sample mean, which is pulled towards the data, so they are slightly too small; dividing by $n - 1$ (the degrees of freedom left after estimating the mean, §3.2) makes $s^2$ an unbiased estimate of $\sigma^2$.

</details>

<!-- q: idea=mean-median-mode type=predict wrong="an outlier moves the median as much as the mean" mirrors=w-describe -->
2. In the explore, the top mark goes from 82 to 100. Predict what happens to the mean, the median and the IQR before you move the slider.

<details>
<summary>Answer</summary>

The mean rises by 18/8 = 2.25; the median does not move (the two middle values are unchanged); the IQR barely moves. The standard deviation grows. Robust measures (median, IQR) ignore how far the extreme is.

</details>

<!-- q: idea=quartiles type=apply mirrors=w-describe -->
3. Find Q₁ and Q₃ of 3, 7, 8, 12, 13, 14, 18, 21, 23 with the $(n + 1)p$ rule.

<details>
<summary>Answer</summary>

n = 9. Q₁ is the 2.5th value: 7 + 0.5×(8 − 7) = 7.5. Q₃ is the 7.5th: 18 + 0.5×(21 − 18) = 19.5. IQR = 12.

</details>

## 2.2 Distributions: binomial, Poisson, normal

### From data to a model of chance

A histogram of real data has a shape. A **distribution** is a mathematical shape that describes how a random quantity tends to fall, and three of them cover most of this course: the **binomial** for counts of successes, the **Poisson** for counts of rare events in a fixed time, and the **normal** for measurements that add up many small effects. (§2.2)

<!-- define: id=random-variable official="Random variable" aka="random variables, probability distribution" -->
> **Random variable** · a quantity whose value depends on chance, described by its **distribution**: the probability of each value (discrete) or a density curve (continuous).
>
> **Background.** Its **expected value** $E[X] = \sum x\,P(x)$ is the probability-weighted mean (§1.1); its variance is $E[(X - \mu)^2]$. A discrete variable has a **probability mass function** $P(X = x)$; a continuous one has a **density**, and probabilities are areas under it.
>
> **Example.** X = number of heads in 3 tosses: P(0) = 1/8, P(1) = 3/8, P(2) = 3/8, P(3) = 1/8; E[X] = 1.5.
>
> **Not to be confused with.** A sample: a sample is data you have; a distribution is the model of where data come from.
>
> **Used for.** Every probability and test in chapters 2, 3 and 9.

<!-- define: id=binomial official="Binomial distribution" aka="binomial, Bernoulli trial" symbol="B(n, p)" -->
> **Binomial distribution** · the number of successes in $n$ independent trials, each a success with probability $p$: $P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}$.
>
> **Background.** Mean $np$, variance $np(1 - p)$. Each trial is a **Bernoulli trial** (two outcomes).
>
> **Example.** 70% of students pass a quiz; of 10, the chance exactly 8 pass is $\binom{10}{8} 0.7^8 0.3^2 = 0.2335$.
>
> **Not to be confused with.** Poisson (§2.2, below): binomial has a fixed number of trials; Poisson counts events with no upper limit.
>
> **Used for.** Pass/fail counts, clicks, defects; logistic regression's model of a yes/no outcome (chapter 6).

<!-- explore: id=binom title="Binomial: k successes in n trials"
in: n = 10 [1..40 step 1] "trials n"; p = 0.7 [0..1 step 0.01] "success probability p"; k = 8 [0..40 step 1] "k"
out: pk = binom_pmf(k, n, p) "P(X = k)" fmt=.4f; ck = binom_cdf(k, n, p) "P(X ≤ k)" fmt=.4f; mu = n*p "mean np" fmt=.2f; sdv = sqrt(n*p*(1-p)) "sd" fmt=.3f
plot: bar binom_pmf(seq(0, n), n, p) start=0 hot=k
axis: xlabel="k successes" ylabel="P(X = k)"
check: pk tol=0.001
-->

![Binomial: k successes in n trials](fig/02-describe/binom.x.svg)

*Figure: Binomial: k successes in n trials. With trials n = 10, success probability p = 0.7, k = 8: P(X = k) = 0.2335; P(X ≤ k) = 0.8507; mean np = 7.00; sd = 1.449.*

<!-- define: id=poisson official="Poisson distribution" aka="Poisson" symbol="λ" -->
> **Poisson distribution** · the number of events in a fixed interval when they happen independently at an average rate $\lambda$: $P(X = k) = \frac{e^{-\lambda}\lambda^k}{k!}$.
>
> **Background.** Mean and variance are both $\lambda$. It is the limit of the binomial when $n$ is large and $p$ small with $np = \lambda$.
>
> **Example.** A server gets 3 errors an hour on average: P(no error in an hour) = $e^{-3} = 0.0498$.
>
> **Not to be confused with.** The exponential distribution, which models the *time between* Poisson events.
>
> **Used for.** Arrivals, defects, rare events.

<!-- define: id=normal official="Normal distribution" aka="normal, Gaussian, bell curve" symbol="N(μ, σ²)" -->
> **Normal distribution** · the symmetric bell curve with mean $\mu$ and standard deviation $\sigma$: density $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-(x - \mu)^2 / 2\sigma^2}$.
>
> **Background.** The **central limit theorem** explains why it is everywhere: the mean of many independent effects is approximately normal, whatever their own shape. About 68%, 95% and 99.7% of values lie within 1, 2 and 3 standard deviations of the mean (the **empirical rule**).
>
> **Example.** If marks are N(60, 10²), about 95% of students score between 40 and 80.
>
> **Not to be confused with.** The t distribution (chapter 3), which has heavier tails and is used when σ is estimated.
>
> **Used for.** z-scores, confidence intervals and tests (chapter 3), regression errors (chapter 4). (§2.2)

<!-- remember: id=empirical kind=pairs hook="68, 95, 99.7" -->
> **Remember: the empirical rule for a normal curve** · *68, 95, 99.7*
>
> - **within 1σ** — about 68% of values
> - **within 2σ** — about 95% (exactly 1.96σ for 95%)
> - **within 3σ** — about 99.7%

<!-- define: id=z-score official="z-score" aka="standard score, standardising, z" symbol="z" -->
> **z-score** · how many standard deviations a value lies from the mean: $z = \frac{x - \mu}{\sigma}$.
>
> **Background.** Standardising turns any normal into the **standard normal** N(0, 1), whose areas are in the z-table (or `normal_cdf`).
>
> **Example.** In N(60, 10²) a mark of 75 has z = 1.5; P(X < 75) = Φ(1.5) = 0.9332.
>
> **Not to be confused with.** The t statistic, which divides by an estimated standard error.
>
> **Used for.** Comparing values on different scales, normal probabilities, the z-test.

<!-- explore: id=normal-area title="Normal probabilities: P(a < X < b)"
in: mu = 60 [0..100 step 1] "mean μ"; sigma = 10 [1..30 step 0.5] "sd σ"; a = 45 [0..120 step 0.5] "from a"; b = 75 [0..120 step 0.5] "to b"
let: za = (a - mu)/sigma; zb = (b - mu)/sigma
out: za "z of a" fmt=.3f; zb "z of b" fmt=.3f; p = normal_cdf(zb) - normal_cdf(za) "P(a < X < b)" fmt=.4f
plot: curve normal_pdf(x,mu,sigma) x=mu-4*sigma..mu+4*sigma shade="x>=a && x<=b" label="N(μ, σ²)"
axis: xlabel="x" ylabel="density"
check: p tol=0.002
-->

![Normal probabilities: P(a < X < b)](fig/02-describe/normal-area.x.svg)

*Figure: Normal probabilities: P(a < X < b). With mean μ = 60, sd σ = 10, from a = 45, to b = 75: z of a = -1.500; z of b = 1.500; P(a < X < b) = 0.8664.*

<!-- formula: id=zscore explore=normal-area -->
> **Formula: z-score**
>
> $$z = \frac{x - \mu}{\sigma}$$
>
> - $x$: the value; $\mu$, $\sigma$: the mean and standard deviation of the distribution
> - $z$: its distance from the mean in standard deviations
>
> **When.** Normal probabilities from a table, comparing values on different scales.

<!-- worked: id=w-normal type=numerical -->
**Worked: a normal probability.** *Q. Marks are normal with mean 60 and sd 10. What fraction of students score between 45 and 75?*

**Answer layout.**

```text
Standardise both limits (2) → read Φ for each (1) → subtract (1) → state the answer as a fraction or percentage (1).
```

$z_a = (45 - 60)/10 = -1.5$, $z_b = (75 - 60)/10 = 1.5$. P = Φ(1.5) − Φ(−1.5) = 0.9332 − 0.0668 = **0.8664**: about 87% of students.

### What goes wrong

**Using the normal for small counts**: the binomial with n = 5 is far from a bell; use the formula. **Confusing σ and σ²**: N(60, 100) means variance 100, sd 10. **A density is not a probability**: the height of the curve at 75 is about 0.013, which is not "the chance of scoring 75"; for a continuous variable that chance is 0, and only areas are probabilities.

**Check yourself**

<!-- q: idea=binomial type=apply mirrors=w-normal -->
1. A machine makes 5% defective chips. In a box of 20, find P(no defective) and the expected number.

<details>
<summary>Answer</summary>

P(0) = 0.95²⁰ = 0.3585. Expected np = 20 × 0.05 = 1.

</details>

<!-- q: idea=z-score type=apply mirrors=w-normal -->
2. Heights are N(165, 8²) cm. What fraction are taller than 181 cm?

<details>
<summary>Answer</summary>

z = (181 − 165)/8 = 2; P(Z > 2) = 1 − 0.9772 = **0.0228**, about 2.3%.

</details>

<!-- q: idea=normal type=explain wrong="the curve's height is the probability of that value" -->
3. Why is P(X = 75) zero for a normal variable, though the curve is above zero at 75?

<details>
<summary>Answer</summary>

For a continuous variable probabilities are areas under the density; a single point has no width, so its area is 0. The height is a density (probability per unit), not a probability.

</details>

<!-- q: idea=poisson type=recall -->
4. State the mean and variance of a Poisson distribution with rate λ.

<details>
<summary>Answer</summary>

Both are λ.

</details>

## 2.3 Practice

<!-- q: idea=variance type=build mirrors=w-describe -->
**Task 1 (build).** For the hours 2, 3, 4, 5, 6, 7, 8, 9 (the class of eight), build the deviation table by hand and find the sample variance and standard deviation. Then check with the hours explore of §1.1.

<!-- checklist: id=desc-hours -->
- [ ] The table has x, x − x̄ and (x − x̄)², with totals.
- [ ] The deviations sum to 0.
- [ ] Σ(x − x̄)² = 42.
- [ ] s² = 42/7 = 6, s = 2.449.

<details>
<summary>Answer</summary>

x̄ = 5.5; deviations −3.5, −2.5, −1.5, −0.5, 0.5, 1.5, 2.5, 3.5 (sum 0); squares sum to 42; s² = 6, s = 2.449.

</details>

<!-- q: idea=mean-median-mode type=apply mirrors=w-freq -->
**Task 2.** Daily sales: 0–10: 3 days, 10–20: 7, 20–30: 12, 30–40: 6, 40–50: 2. Find the mean and the median.

<details>
<summary>Answer</summary>

Mid-points 5, 15, 25, 35, 45; Σfx = 15 + 105 + 300 + 210 + 90 = 720; N = 30; mean = **24**. N/2 = 15; cumulative 3, 10, 22: the median class is 20–30; median = 20 + (15 − 10)/12 × 10 = **24.17**.

</details>

<!-- q: idea=poisson type=apply unseen="call-centre" mirrors=w-normal -->
**Task 3 (unseen).** A help desk receives on average 4 calls in 10 minutes. (a) Find the probability of exactly 2 calls in 10 minutes. (b) Find the probability of no call in 5 minutes. (c) Which distribution would you use for the waiting time until the next call?

<details>
<summary>Answer</summary>

(a) λ = 4: P(2) = e⁻⁴4²/2! = 0.1465. (b) In 5 minutes λ = 2: P(0) = e⁻² = 0.1353. (c) The exponential distribution with rate 0.4 per minute, the time between Poisson events.

</details>

<!-- q: idea=variance type=apply mirrors=w-describe -->
**Task (code).** Write a Python program that prints the mean, the sample variance and the sample standard deviation of the hours 2 to 9 without any library, each rounded to 4 places. Run it and compare with the hand working.

<details>
<summary>Answer</summary>

<!-- code: id=ch2-desc check="python3 ch2-desc.py" -->
```python
hours = [2, 3, 4, 5, 6, 7, 8, 9]
n = len(hours)
mean = sum(hours) / n
var = sum((h - mean) ** 2 for h in hours) / (n - 1)
print("mean", round(mean, 4))
print("variance", round(var, 4))
print("sd", round(var ** 0.5, 4))
```
```text
mean 5.5
variance 6.0
sd 2.4495
```

</details>

