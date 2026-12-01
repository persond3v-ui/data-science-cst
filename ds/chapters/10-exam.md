# Chapter 10: The exam

<!-- contents -->
- [10.1 The paper and its frames](#101-the-paper-and-its-frames)
- [10.2 Mock paper A](#102-mock-paper-a)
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

