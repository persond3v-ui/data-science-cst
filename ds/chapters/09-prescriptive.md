# Chapter 9: Prescriptive analytics and Bayesian learning

<!-- contents -->
- [9.1 Designed experiments, active and reinforcement learning](#91-designed-experiments-active-and-reinforcement-learning)
- [9.2 Bayesian learning and graphical models](#92-bayesian-learning-and-graphical-models)
- [9.3 Practice](#93-practice)
<!-- /contents -->

## 9.1 Designed experiments, active and reinforcement learning

### From predicting to deciding

Descriptive analytics says what happened (chapter 2); predictive analytics says what will happen (chapters 4 to 8); **prescriptive analytics** says what to *do*. To decide well you need to know what an action *causes*, and the surest way to learn that is to act on purpose and measure. This section covers three ways of learning by acting: designed experiments choose who gets which treatment; active learning chooses which data to label; reinforcement learning chooses actions and learns from their rewards.

<!-- define: id=experiment-design official="Design of experiments" aka="designed experiment, A/B test, randomisation, control group, blocking, replication, factorial design" -->
> **Design of experiments** · planning how to assign treatments to units so that the effect of the treatment can be measured without bias and with enough precision.
>
> **Background.** Four principles: **control** (compare with a group that gets no treatment or the old one), **randomisation** (assign by chance, so the groups differ only by the treatment and luck), **replication** (enough units to see the effect through the noise), **blocking** (group similar units, such as the same section, and randomise within each block). An **A/B test** is the two-group case, analysed with a two-sample test (§3.2). A **2^k factorial design** tests k factors at two levels each in all combinations, and also measures their **interactions**. The sample size for each group to detect a difference δ with power 1 − β at level α is $n = \frac{2(z_{1-\alpha/2} + z_{1-\beta})^2\sigma^2}{\delta^2}$.
>
> **Example.** Below: how many students per group to detect a 5-mark gain from a new revision method.
>
> **Not to be confused with.** An observational study: comparing students who *chose* the new method with those who did not mixes the method's effect with whatever made them choose it.
>
> **Used for.** Module 8; lab 9; every causal claim.

<!-- formula: id=ss-f explore=ab -->
> **Formula: sample size per group for an A/B test**
>
> $$n = \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2}$$
>
> - $\delta$: the smallest difference worth detecting; $\sigma$: the outcome's standard deviation
> - $\alpha$: the significance level; $1 - \beta$: the power, the chance of detecting a real δ
>
> **When.** Planning an experiment before collecting any data.

<!-- explore: id=ab title="How many units does an A/B test need?"
in: d = 5 [0.5..20 step 0.5] "difference to detect δ"; s = 12 [1..40 step 0.5] "standard deviation σ"; a = 0.05 [0.01..0.2 step 0.01] "level α"; pw = 0.8 [0.5..0.99 step 0.01] "power 1 − β"
let: za = normal_inv(1 - a/2); zb = normal_inv(pw)
out: za "z for α/2" fmt=.3f; zb "z for power" fmt=.3f; n = 2*(za + zb)^2*s^2/d^2 "units per group" fmt=.1f; need = ceil(n) "round up to" fmt=.0f
plot: curve 2*(za+zb)^2*s^2/x^2 x=1..20 mark=d label="n against δ"
axis: xlabel="δ" ylabel="units per group" y=0..500
check: n tol=0.5
-->

![How many units does an A/B test need?](fig/09-prescriptive/ab.x.svg)

*Figure: How many units does an A/B test need?. With difference to detect δ = 5, standard deviation σ = 12, level α = 0.05, power 1 − β = 0.8: z for α/2 = 1.960; z for power = 0.842; units per group = 90.4; round up to = 91.*

<!-- worked: id=w-ab type=numerical -->
**Worked: planning an A/B test.** *Q. Marks have σ = 12. How many students per group are needed to detect a 5-mark gain from a new revision method at α = 0.05 with 80% power? Describe the design.*

**Answer layout.**

```text
Formula with z values (1) → substitute and round up (1) → design: control, randomise, replicate, block (2) → the test you will run afterwards (1).
```

$z_{0.975} = 1.960$, $z_{0.8} = 0.842$; $n = 2(2.802)^2(144)/25 = $ <span data-x="ab.n">90.4</span>, so **<span data-x="ab.need">91</span> per group**. Design: a control group with the old method; assign students by random draw *within each section* (blocking by section); measure everyone with the same paper; compare the groups with a two-sample t-test (§3.2).

<!-- define: id=active-learning official="Active learning" aka="uncertainty sampling, query strategy, oracle, query by committee" -->
> **Active learning** · a learner that chooses which unlabelled examples to ask a human (the **oracle**) to label, picking the ones it expects to learn most from, so that fewer labels reach the same accuracy.
>
> **Background.** **Uncertainty sampling** asks about the point the model is least sure of: for a probabilistic classifier, the one with $p$ nearest 0.5, or with the highest entropy $-\sum p_c\log_2 p_c$. **Query by committee** trains several models and asks about the point they disagree on most. The loop: train on the few labels, score the pool, query the best point, add its label, repeat.
>
> **Example.** A model gives three unlabelled emails spam probabilities 0.95, 0.52 and 0.10: ask about the second.
>
> **Not to be confused with.** Online learning (§8.3), where the data arrive and the learner takes them as they come; here the learner chooses.
>
> **Used for.** Data where labels are expensive: medical images, legal documents.

<!-- define: id=reinforcement-learning official="Reinforcement learning" aka="RL, agent, environment, reward, policy, Markov decision process, MDP, Q-learning, discount factor, exploration, exploitation, epsilon-greedy" -->
> **Reinforcement learning** · learning a **policy** (which action to take in each state) from **rewards**, by an **agent** that acts in an **environment** and observes what follows.
>
> **Background.** The setting is a **Markov decision process**: states $s$, actions $a$, rewards $r$, and a **discount factor** $\gamma \in [0, 1)$ that makes future rewards count less; the agent maximises the **return** $G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$. **Q-learning** learns the value of each state-action pair: $Q(s, a) \leftarrow Q(s, a) + \alpha\,[r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$, the bracket being the **temporal-difference error**. The agent must balance **exploration** (trying actions to learn) against **exploitation** (taking the best known action); **ε-greedy** explores with probability ε.
>
> **Example.** Below: one Q-learning update.
>
> **Not to be confused with.** Supervised learning: no one gives the right action, only a reward, often long after the action.
>
> **Used for.** Module 8; games, robotics, recommendation, ad bidding.

<!-- explore: id=qlearn title="One Q-learning update"
in: q = 2 [-10..10 step 0.5] "current Q(s, a)"; r = 1 [-10..10 step 0.5] "reward r"; qn = 5 [-10..10 step 0.5] "best next value max Q(s′, a′)"; g = 0.9 [0..0.99 step 0.01] "discount γ"; al = 0.5 [0.01..1 step 0.01] "learning rate α"
let: target = r + g*qn; td = target - q
out: target "target r + γ·max Q(s′, ·)" fmt=.3f; td "TD error" fmt=.3f; newq = q + al*td "new Q(s, a)" fmt=.3f
plot: bar [q, target, q + al*td] labels="old Q, target, new Q"
axis: ylabel="value"
check: newq tol=0.002
-->

![One Q-learning update](fig/09-prescriptive/qlearn.x.svg)

*Figure: One Q-learning update. With current Q(s, a) = 2, reward r = 1, best next value max Q(s′, a′) = 5, discount γ = 0.9, learning rate α = 0.5: target r + γ·max Q(s′, ·) = 5.500; TD error = 3.500; new Q(s, a) = 3.750.*

<!-- worked: id=w-q type=numerical -->
**Worked: Q-learning by hand.** *Q. An agent in state s takes action a, gets reward 1 and lands in s′, where its Q-values are 5 and 3. With Q(s, a) = 2, α = 0.5 and γ = 0.9, update Q(s, a). Then find the return of the reward sequence 1, 0, 0, 10 with γ = 0.9.*

**Answer layout.**

```text
Target r + γ max Q(s′, ·) (1) → TD error (1) → the update (1) → the return as a discounted sum, term by term (2).
```

Target = 1 + 0.9 × 5 = <span data-x="qlearn.target">5.500</span>; TD error = 5.5 − 2 = <span data-x="qlearn.td">3.500</span>; new Q = 2 + 0.5 × 3.5 = <span data-x="qlearn.newq">3.750</span>. Return: $1 + 0.9(0) + 0.81(0) + 0.729(10) = 8.29$. The distant reward of 10 is worth 7.29 now.

<!-- remember: id=doe kind=list hook="Careful Researchers Repeat Blocks" -->
> **Remember: the four principles of a designed experiment** · *Careful Researchers Repeat Blocks*
>
> 1. **C**ontrol: a comparison group
> 2. **R**andomise: assign treatments by chance
> 3. **R**eplicate: enough units to see the effect
> 4. **B**lock: randomise within groups of similar units

### What goes wrong

**Peeking**: stopping an A/B test the moment p < 0.05 inflates false positives; fix n in advance. **No randomisation**: letting teachers choose which sections get the new method confounds the method with the teacher. **Pure exploitation in RL**: an agent that never explores can lock onto the first decent action and never find the best one.

**Check yourself**

<!-- q: idea=experiment-design type=apply mirrors=w-ab -->
1. With σ = 10, α = 0.05 and 90% power (z = 1.282), how many units per group detect δ = 4?

<details>
<summary>Answer</summary>

n = 2(1.960 + 1.282)²(100)/16 = 2(10.51)(100)/16 = 131.4, so **132** per group.

</details>

<!-- q: idea=reinforcement-learning type=apply mirrors=w-q -->
2. Q(s, a) = 4, reward −1, best next Q = 6, γ = 0.5, α = 0.2. Update Q(s, a).

<details>
<summary>Answer</summary>

Target = −1 + 3 = 2; TD error = 2 − 4 = −2; new Q = 4 + 0.2(−2) = **3.6**.

</details>

<!-- q: idea=active-learning type=explain wrong="ask about the point the model is most confident on" -->
3. A model's spam probabilities for four unlabelled emails are 0.9, 0.45, 0.2 and 0.7. Which should it ask about under uncertainty sampling, and why?

<details>
<summary>Answer</summary>

The 0.45 email: it is closest to 0.5, so its label tells the model most.

</details>

## 9.2 Bayesian learning and graphical models

### Beliefs that update

Bayes' rule (§1.3) turned a probability around. **Bayesian learning** (§9.2, defined below) uses it to learn: start with a belief about an unknown quantity, see data, and update the belief. The answer is not one number but a whole distribution of plausible values, which says how sure you are.

<!-- define: id=bayesian-inference official="Bayesian inference" aka="conjugate prior, Beta distribution, MAP, credible interval, Bayesian learning" -->
> **Bayesian inference** · updating a **prior** distribution $P(\theta)$ for an unknown $\theta$ with the **likelihood** $P(D \mid \theta)$ of the data to get the **posterior** $P(\theta \mid D) = \frac{P(D \mid \theta)P(\theta)}{P(D)} \propto$ likelihood × prior.
>
> **Background.** With a **conjugate prior** the posterior has the same form as the prior. For a success rate $\theta$ with a $\text{Beta}(a, b)$ prior and $k$ successes in $n$ trials, the posterior is $\text{Beta}(a + k,\ b + n - k)$, with mean $\frac{a + k}{a + b + n}$: the prior acts like $a$ earlier successes and $b$ earlier failures. The **MAP** estimate is the posterior's peak, $\frac{a + k - 1}{a + b + n - 2}$; with a flat prior $\text{Beta}(1, 1)$ it equals the sample proportion. A 95% **credible interval** holds θ with probability 0.95, given the data.
>
> **Example.** Prior Beta(2, 2), 7 passes out of 10: posterior Beta(9, 5), mean 9/14 = 0.643.
>
> **Not to be confused with.** A confidence interval (§3.1), whose 95% is about the method across repeated samples, not about θ.
>
> **Used for.** The Bayesian questions (CO4); spam filters, A/B tests with small samples.

<!-- formula: id=beta-f explore=beta -->
> **Formula: the Beta-binomial update**
>
> $$\text{Beta}(a, b) \xrightarrow{\ k \text{ of } n\ } \text{Beta}(a + k,\ b + n - k), \qquad E[\theta \mid D] = \frac{a + k}{a + b + n}$$
>
> - $a, b$: the prior's pseudo-counts of successes and failures
> - $k, n$: the successes and trials observed
>
> **When.** Learning a proportion (a pass rate, a click rate) from counts.

<!-- explore: id=beta title="Bayesian update of a pass rate"
in: a = 2 [0.5..20 step 0.5] "prior a"; b = 2 [0.5..20 step 0.5] "prior b"; k = 7 [0..50 step 1] "passes k"; n = 10 [1..50 step 1] "students n"
let: A = a + k; B = b + n - k
out: A "posterior a + k" fmt=.1f; B "posterior b + n − k" fmt=.1f; pm = A/(A + B) "posterior mean" fmt=.4f; map = (A - 1)/(A + B - 2) "MAP" fmt=.4f; pr = 1 - betainc(A, B, 0.5) "P(θ > 0.5 | data)" fmt=.4f
plot: curve exp(gammaln(a+b)-gammaln(a)-gammaln(b)+(a-1)*log(x)+(b-1)*log(1-x)) x=0.001..0.999 label="prior" cls=blue
plot: curve exp(gammaln(A+B)-gammaln(A)-gammaln(B)+(A-1)*log(x)+(B-1)*log(1-x)) x=0.001..0.999 shade="x>0.5" label="posterior" cls=red
plot: vline k/n label="k/n"
axis: xlabel="pass rate θ" ylabel="density"
check: pm tol=0.001
-->

![Bayesian update of a pass rate](fig/09-prescriptive/beta.x.svg)

*Figure: Bayesian update of a pass rate. With prior a = 2, prior b = 2, passes k = 7, students n = 10: posterior a + k = 9.0; posterior b + n − k = 5.0; posterior mean = 0.6429; MAP = 0.6667; P(θ > 0.5 | data) = 0.8666.*

<!-- steps: id=derive-beta kind=derive title="Why a Beta prior gives a Beta posterior"
start: prior ∝ θ^(a−1)(1 − θ)^(b−1),  likelihood ∝ θ^k (1 − θ)^(n−k)
---
do: multiply likelihood by prior
show: posterior ∝ θ^k (1 − θ)^(n−k) · θ^(a−1)(1 − θ)^(b−1) ; mark: θ^k (1 − θ)^(n−k)
say: Bayes' rule up to the constant P(D), which does not depend on θ.
---
do: add the powers of θ and of 1 − θ
show: posterior ∝ θ^(a+k−1)(1 − θ)^(b+n−k−1) ; mark: a+k−1
say: Same base, so the exponents add.
---
do: recognise the shape
show: posterior = Beta(a + k, b + n − k) ; mark: Beta(a + k, b + n − k)
say: It is the Beta form again; the constant is whatever makes it integrate to 1. That is what conjugate means.
---
do: read off the mean
show: E[θ | D] = (a + k)/(a + b + n) ; mark: (a + k)/(a + b + n)
say: A Beta(α, β) has mean α/(α + β): a blend of the prior mean a/(a + b) and the data's k/n.
-->
![Animation in 4 steps: Why a Beta prior gives a Beta posterior. It starts with multiply likelihood by prior and ends with read off the mean: A Beta(α, β) has mean α/(α + β): a blend of the prior mean a/(a + b) and the data's k/n.](fig/09-prescriptive/derive-beta.gif)

### Naive Bayes: Bayes' rule as a classifier

<!-- define: id=naive-bayes official="Naive Bayes classifier" aka="naive Bayes, Laplace smoothing, conditional independence assumption" -->
> **Naive Bayes classifier** · a classifier that picks the class $c$ with the largest $P(c)\prod_j P(x_j \mid c)$, assuming the inputs are **independent given the class**.
>
> **Background.** The assumption is "naive" because it is rarely true, but the classifier often ranks classes correctly anyway, needs only counts, and trains in one pass. A count of zero makes the whole product zero; **Laplace smoothing** adds 1 to every count: $P(x_j = v \mid c) = \frac{\text{count} + 1}{n_c + k}$, with $k$ the number of values of $x_j$.
>
> **Example.** Below.
>
> **Not to be confused with.** A Bayesian network (§9.2, below), which allows dependencies between inputs.
>
> **Used for.** The naive Bayes numerical; spam filtering and text classification.

<!-- worked: id=w-nb type=numerical -->
**Worked: naive Bayes by hand.** *Q. From eight students' records (study: high/low, attend: high/low, result), classify a student with study = high, attend = low.*

**Answer layout.**

```text
Priors (1) → each conditional probability as a count fraction (2) → the two products (1) → normalise and predict (1).
```

<!-- engine: stats do=naive-bayes query="study=high;attend=low"
study, attend, result
high, high, pass
high, high, pass
high, low, pass
low, high, pass
low, high, pass
low, low, fail
high, low, fail
low, low, fail
-->

<!-- engine-out: engine-216 (made by scripts/us_engine.py; do not edit) -->
Query: study = high, attend = low.

P(class | x) ∝ P(class) × Π P(xⱼ | class), each feature assumed independent given the class:

- **fail:** P(fail) = 3/8 × P(study=high | fail) = 1/3 × P(attend=low | fail) = 3/3 = **0.125**
- **pass:** P(pass) = 5/8 × P(study=high | pass) = 3/5 × P(attend=low | pass) = 1/5 = **0.075**

Normalised: P(fail | x) = 0.125 / 0.2 = 0.625; P(pass | x) = 0.075 / 0.2 = 0.375.

**Prediction: fail.**
<!-- /engine-out -->

### Graphical models: drawing the dependencies

<!-- define: id=graphical-model official="Probabilistic graphical model" aka="graphical model, Bayesian network, belief network, DAG, Markov random field, hidden Markov model, conditional independence" -->
> **Probabilistic graphical model** · a graph whose nodes are random variables and whose edges show direct dependence; a **Bayesian network** is a directed acyclic graph (DAG) in which each node has a table $P(X \mid \text{parents}(X))$.
>
> **Background.** The joint distribution factorises: $P(x_1, \dots, x_n) = \prod_i P(x_i \mid \text{parents}(x_i))$. This saves parameters: 5 binary variables need $2^5 - 1 = 31$ numbers in a full joint table, but far fewer if each has at most two parents. A node is conditionally independent of its non-descendants given its parents. **Markov random fields** use undirected edges; a **hidden Markov model** is a chain of hidden states each emitting an observation. Naive Bayes is the simplest Bayesian network: the class points to every input.
>
> **Example.** Rain → WetGrass ← Sprinkler, below.
>
> **Not to be confused with.** A causal diagram: the arrows of a Bayesian network encode dependence; reading them as causes needs extra assumptions.
>
> **Used for.** The Bayesian network questions; medical diagnosis, speech recognition.

<!-- worked: id=w-bn type=numerical -->
**Worked: a probability from a Bayesian network.** *Q. P(Rain) = 0.2, P(Sprinkler) = 0.3, independent. P(Wet | R, S) = 0.99, P(Wet | R, ¬S) = 0.9, P(Wet | ¬R, S) = 0.8, P(Wet | ¬R, ¬S) = 0.05. Find P(Rain, ¬Sprinkler, Wet), P(Wet) and P(Rain | Wet).*

**Answer layout.**

```text
Draw the DAG and write the factorisation (1) → the one joint term (1) → P(Wet) by summing the four joint terms (2) → Bayes for P(Rain | Wet) (1).
```

Factorise: P(R, S, W) = P(R) P(S) P(W | R, S). P(R, ¬S, W) = 0.2 × 0.7 × 0.9 = **0.126**. P(W) sums four terms: 0.2 × 0.3 × 0.99 = 0.0594; 0.126; 0.8 × 0.3 × 0.8 = 0.192; 0.8 × 0.7 × 0.05 = 0.028; total **0.4054**. P(R | W) = (0.0594 + 0.126)/0.4054 = **0.457**: seeing wet grass more than doubles the belief in rain, from 0.2.

<!-- explore: id=bn title="Rain, sprinkler, wet grass"
in: pr = 0.2 [0..1 step 0.01] "P(Rain)"; ps = 0.3 [0..1 step 0.01] "P(Sprinkler)"; w11 = 0.99 [0..1 step 0.01] "P(Wet | R, S)"; w10 = 0.9 [0..1 step 0.01] "P(Wet | R, ¬S)"; w01 = 0.8 [0..1 step 0.01] "P(Wet | ¬R, S)"; w00 = 0.05 [0..1 step 0.01] "P(Wet | ¬R, ¬S)"
let: j = [pr*ps*w11, pr*(1-ps)*w10, (1-pr)*ps*w01, (1-pr)*(1-ps)*w00]
out: pw = sum(j) "P(Wet)" fmt=.4f; prw = (j[1] + j[2])/sum(j) "P(Rain | Wet)" fmt=.4f; psw = (j[1] + j[3])/sum(j) "P(Sprinkler | Wet)" fmt=.4f
plot: bar j labels="R S, R ¬S, ¬R S, ¬R ¬S"
axis: ylabel="P(…, Wet)"
check: pw tol=0.0005; prw tol=0.001
-->

![Rain, sprinkler, wet grass](fig/09-prescriptive/bn.x.svg)

*Figure: Rain, sprinkler, wet grass. With P(Rain) = 0.2, P(Sprinkler) = 0.3, P(Wet | R, S) = 0.99, P(Wet | R, ¬S) = 0.9, P(Wet | ¬R, S) = 0.8, P(Wet | ¬R, ¬S) = 0.05: P(Wet) = 0.4054; P(Rain | Wet) = 0.4573; P(Sprinkler | Wet) = 0.6201.*

<!-- remember: id=bayes-parts kind=sequence hook="Prior, Likelihood, Posterior" -->
> **Remember: the Bayesian update** · *Prior, Likelihood, Posterior*
>
> 1. **P**rior: what you believe before the data
> 2. **L**ikelihood: how probable the data are under each value
> 3. **P**osterior: prior × likelihood, normalised; tomorrow's prior

### What goes wrong

**A zero count in naive Bayes** wipes out a class; smooth. **A strong prior on little data** decides the answer by itself; report what the prior was. **Reading a credible interval as a confidence interval**, or the reverse: say which one you computed. **Forgetting to normalise**: likelihood × prior is proportional to the posterior, not equal to it.

**Check yourself**

<!-- q: idea=bayesian-inference type=apply mirrors=w-bn -->
1. A Beta(1, 1) prior on a click rate; 3 clicks in 20 views. Give the posterior, its mean and its MAP.

<details>
<summary>Answer</summary>

Beta(4, 18); mean 4/22 = **0.182**; MAP 3/20 = **0.15** (the sample proportion, because the prior is flat).

</details>

<!-- q: idea=graphical-model type=apply mirrors=w-bn -->
2. In the worked network, find P(Sprinkler | Wet).

<details>
<summary>Answer</summary>

(0.0594 + 0.192)/0.4054 = **0.620**.

</details>

<!-- q: idea=naive-bayes type=explain wrong="naive Bayes assumes the inputs are independent of the class" -->
3. What exactly does naive Bayes assume is independent?

<details>
<summary>Answer</summary>

The inputs, *given the class*: P(x₁, x₂ | c) = P(x₁ | c)P(x₂ | c). The inputs certainly depend on the class; that is what the classifier uses.

</details>

## 9.3 Practice

<!-- q: idea=bayesian-inference type=build mirrors=w-bn -->
**Task 1 (build).** Show that a Beta(a, b) prior with k successes in n trials gives a Beta(a + k, b + n − k) posterior, then use it: a coaching centre claims a 90% pass rate; with a Beta(9, 1) prior, 12 of your 20 classmates pass. Give the posterior mean and say whether the claim survives.

<!-- checklist: id=beta-build -->
- [ ] Likelihood θᵏ(1 − θ)ⁿ⁻ᵏ and prior θᵃ⁻¹(1 − θ)ᵇ⁻¹ are written.
- [ ] The exponents are added to give θᵃ⁺ᵏ⁻¹(1 − θ)ᵇ⁺ⁿ⁻ᵏ⁻¹.
- [ ] The posterior is named Beta(21, 9).
- [ ] The posterior mean 21/30 = 0.7 is computed.
- [ ] The conclusion compares 0.7 with the claimed 0.9.

<details>
<summary>Answer</summary>

Posterior Beta(9 + 12, 1 + 8) = Beta(21, 9); mean 0.70. Even starting from a prior that believed the claim (mean 0.9), the data pull the estimate to 0.7: the claim does not survive.

</details>

<!-- q: idea=reinforcement-learning type=apply mirrors=w-q -->
**Task 2.** An agent moves along states A → B → C (end). Rewards: 0 for A → B, 10 for B → C. All Q-values start at 0; α = 0.5, γ = 0.9. Run two episodes of Q-learning (the agent always moves right) and give Q(A, right) and Q(B, right) after each.

<details>
<summary>Answer</summary>

Episode 1: Q(A) = 0 + 0.5(0 + 0.9 × 0 − 0) = 0; Q(B) = 0 + 0.5(10 + 0 − 0) = 5. Episode 2: Q(A) = 0 + 0.5(0 + 0.9 × 5 − 0) = **2.25**; Q(B) = 5 + 0.5(10 − 5) = **7.5**. The reward spreads backwards one state per episode.

</details>

<!-- q: idea=naive-bayes type=apply unseen="crop" mirrors=w-nb -->
**Task 3 (unseen).** An agriculture office records 10 fields: soil (loam/clay), rain (good/poor) and yield (high/low). High (6 fields): loam 5, clay 1; rain good 4, poor 2. Low (4 fields): loam 1, clay 3; rain good 1, poor 3. Classify a clay field with good rain, (a) without smoothing and (b) with Laplace smoothing.

<details>
<summary>Answer</summary>

(a) High: 0.6 × 1/6 × 4/6 = 0.0667; low: 0.4 × 3/4 × 1/4 = 0.075. Predict **low** (0.0667/0.1417 = 0.47 high). (b) High: 0.6 × 2/8 × 5/8 = 0.0938; low: 0.4 × 4/6 × 2/6 = 0.0889. Predict **high**, narrowly. Smoothing matters with small counts: report it.

</details>

<!-- q: idea=bayesian-inference type=apply mirrors=w-bn -->
**Task (code).** Write a Python program that updates a Beta(2, 2) prior with 7 passes out of 10 and prints the posterior parameters, mean, MAP and P(θ > 0.5), using `math` only (integrate the density numerically).

<details>
<summary>Answer</summary>

<!-- code: id=ch9-beta check="python3 ch9-beta.py" -->
```python
import math
a, b, k, n = 2, 2, 7, 10
A, B = a + k, b + n - k
logc = math.lgamma(A + B) - math.lgamma(A) - math.lgamma(B)
pdf = lambda t: math.exp(logc + (A - 1) * math.log(t) + (B - 1) * math.log(1 - t))
steps = 100000
h = 0.5 / steps
above = sum(pdf(0.5 + (i + 0.5) * h) for i in range(steps)) * h
print("posterior Beta(%d, %d)" % (A, B))
print("mean %.4f  MAP %.4f  P(theta > 0.5) %.4f" % (A / (A + B), (A - 1) / (A + B - 2), above))
```
```text
posterior Beta(9, 5)
mean 0.6429  MAP 0.6667  P(theta > 0.5) 0.8666
```

</details>
