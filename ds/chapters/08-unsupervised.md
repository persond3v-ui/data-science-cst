# Chapter 8: Unsupervised learning and big data

<!-- contents -->
- [8.1 Clustering](#81-clustering)
- [8.2 Association rules](#82-association-rules)
- [8.3 Big data analytics](#83-big-data-analytics)
- [8.4 Practice](#84-practice)
<!-- /contents -->

## 8.1 Clustering

### Learning without labels

Every model so far learned from examples with answers: marks, pass or fail. **Unsupervised learning** has no answers, only the inputs, and looks for structure in them. The commonest question is: which points belong together? A college might group students by study habits to design support classes, without anyone having labelled the groups first.

<!-- define: id=kmeans official="k-means clustering" aka="k-means, centroid, within-cluster sum of squares, WCSS, elbow method, inertia" -->
> **k-means clustering** · a method that splits n points into k groups by repeating two steps until nothing changes: **assign** each point to the nearest **centroid**, then **update** each centroid to the mean of its points.
>
> **Background.** It minimises the **within-cluster sum of squares** $\text{WCSS} = \sum_{j=1}^{k}\sum_{x \in C_j}\lVert x - \mu_j\rVert^2$. Each step can only lower WCSS, so it always converges, but to a *local* minimum that depends on the starting centroids: run it several times (or use k-means++ starting points) and keep the best. Choose k by the **elbow method**: plot WCSS against k and pick the bend where adding a cluster stops helping much. Scale the inputs first: it uses distances.
>
> **Example.** Below: the class of eight ([[ex:class8]]) by hours and marks, k = 2.
>
> **Not to be confused with.** kNN (§5.2): kNN is supervised classification by neighbours; k-means finds groups with no labels.
>
> **Used for.** Lab 8; the k-means numerical.

<!-- formula: id=wcss-f explore=elbow -->
> **Formula: within-cluster sum of squares**
>
> $$\text{WCSS} = \sum_{j=1}^{k}\sum_{x \in C_j}\lVert x - \mu_j\rVert^2$$
>
> - $C_j$: the points in cluster $j$; $\mu_j$: its centroid (mean)
>
> **When.** Judging a clustering, and choosing k by the elbow.

<!-- worked: id=w-km type=numerical -->
**Worked: k-means by hand.** *Q. Cluster the eight students on (hours, marks) into k = 2 groups, starting with Ana and Dev as centroids. Show each iteration.*

**Answer layout.**

```text
Starting centroids (1) → iteration table: distance to each centroid, cluster (2) → new centroids as means (1) → repeat until no point moves; final WCSS (1).
```

<!-- engine: stats do=kmeans k=2 init=1,4 steps=km-class
name, hours, marks
Ana, 2, 45
Bikram, 3, 50
Chitra, 4, 58
Dev, 5, 55
Esha, 6, 66
Farhan, 7, 70
Gopal, 8, 74
Hema, 9, 82
-->

<!-- engine-out: km-class (made by scripts/us_engine.py; do not edit) -->
Start: centroids C1 = (2, 45); C2 = (5, 55).

**Iteration 1.** Distance to each centroid; each point joins the nearest.

| Point | hours | marks | d to C1 | d to C2 | Cluster |
|---|---|---|---|---|---|
| Ana | 2 | 45 | 0 | 10.4403 | C1 |
| Bikram | 3 | 50 | 5.099 | 5.3852 | C1 |
| Chitra | 4 | 58 | 13.1529 | 3.1623 | C2 |
| Dev | 5 | 55 | 10.4403 | 0 | C2 |
| Esha | 6 | 66 | 21.3776 | 11.0454 | C2 |
| Farhan | 7 | 70 | 25.4951 | 15.1327 | C2 |
| Gopal | 8 | 74 | 29.6142 | 19.2354 | C2 |
| Hema | 9 | 82 | 37.6563 | 27.2947 | C2 |

New centroids (the mean of each cluster): C1 = (2.5, 47.5); C2 = (6.5, 67.5).

**Iteration 2.** Distance to each centroid; each point joins the nearest.

| Point | hours | marks | d to C1 | d to C2 | Cluster |
|---|---|---|---|---|---|
| Ana | 2 | 45 | 2.5495 | 22.9456 | C1 |
| Bikram | 3 | 50 | 2.5495 | 17.8466 | C1 |
| Chitra | 4 | 58 | 10.6066 | 9.8234 | C2 |
| Dev | 5 | 55 | 7.9057 | 12.5897 | C1 |
| Esha | 6 | 66 | 18.8282 | 1.5811 | C2 |
| Farhan | 7 | 70 | 22.9456 | 2.5495 | C2 |
| Gopal | 8 | 74 | 27.0647 | 6.6708 | C2 |
| Hema | 9 | 82 | 35.107 | 14.7139 | C2 |

New centroids (the mean of each cluster): C1 = (3.3333, 50); C2 = (6.8, 70).

**Iteration 3.** Distance to each centroid; each point joins the nearest.

| Point | hours | marks | d to C1 | d to C2 | Cluster |
|---|---|---|---|---|---|
| Ana | 2 | 45 | 5.1747 | 25.4566 | C1 |
| Bikram | 3 | 50 | 0.3333 | 20.3578 | C1 |
| Chitra | 4 | 58 | 8.0277 | 12.3223 | C1 |
| Dev | 5 | 55 | 5.2705 | 15.1076 | C1 |
| Esha | 6 | 66 | 16.2207 | 4.0792 | C2 |
| Farhan | 7 | 70 | 20.3333 | 0.2 | C2 |
| Gopal | 8 | 74 | 24.4495 | 4.1761 | C2 |
| Hema | 9 | 82 | 32.4979 | 12.2 | C2 |

New centroids (the mean of each cluster): C1 = (3.5, 52); C2 = (7.5, 73).

**Iteration 4.** Distance to each centroid; each point joins the nearest.

| Point | hours | marks | d to C1 | d to C2 | Cluster |
|---|---|---|---|---|---|
| Ana | 2 | 45 | 7.1589 | 28.5351 | C1 |
| Bikram | 3 | 50 | 2.0616 | 23.4361 | C1 |
| Chitra | 4 | 58 | 6.0208 | 15.4029 | C1 |
| Dev | 5 | 55 | 3.3541 | 18.1728 | C1 |
| Esha | 6 | 66 | 14.2215 | 7.1589 | C2 |
| Farhan | 7 | 70 | 18.3371 | 3.0414 | C2 |
| Gopal | 8 | 74 | 22.4555 | 1.118 | C2 |
| Hema | 9 | 82 | 30.5 | 9.1241 | C2 |

No point changed cluster: **k-means has converged after 3 updates.**

Within-cluster sum of squares (SSE) = **248**.

![Animation in 4 steps: k-means, one iteration at a time. It starts with iteration 1: assign and ends with iteration 4: assign: Each point joins its nearest centroid. Nothing moved: the clusters are final.](fig/08-unsupervised/km-class.gif)
<!-- /engine-out -->

Read the result: two groups, a lower one (fewer hours, lower marks) and an upper one. Notice that marks dominate the distance, because their numbers are ten times bigger than hours: standardise both first in real work.

<!-- explore: id=elbow title="The elbow: WCSS as k grows"
in: w = [1100, 260, 120, 80, 55, 38, 22, 0] "WCSS for k = 1, 2, …, 8 (an example data set)"
out: drop1 = w[1] - w[2] "drop from k = 1 to 2" fmt=.0f; drop2 = w[2] - w[3] "drop from k = 2 to 3" fmt=.0f; drop3 = w[3] - w[4] "drop from k = 3 to 4" fmt=.0f
plot: line seq(1, 8) w
axis: xlabel="k" ylabel="WCSS"
check: drop1 tol=0.5
-->

![The elbow: WCSS as k grows](fig/08-unsupervised/elbow.x.svg)

*Figure: The elbow: WCSS as k grows. drop from k = 1 to 2 = 840; drop from k = 2 to 3 = 140; drop from k = 3 to 4 = 40.*

<!-- define: id=hierarchical-clustering official="Hierarchical clustering" aka="agglomerative clustering, dendrogram, linkage, single linkage, complete linkage, average linkage" -->
> **Hierarchical clustering** · clustering that builds a tree of merges (**agglomerative**: start with every point alone, repeatedly merge the two closest clusters) and draws it as a **dendrogram**; cutting the tree at a height gives the clusters.
>
> **Background.** The distance between clusters is the **linkage**: **single** (closest pair of points; makes long chains), **complete** (farthest pair; compact clusters), **average** (mean of all pairs), Ward (smallest rise in WCSS). No k is needed in advance: choose it by where you cut. Cost grows as $n^2$ in memory, so it suits small data.
>
> **Example.** Below: five points, single linkage.
>
> **Not to be confused with.** k-means, which needs k first and gives one flat partition.
>
> **Used for.** The dendrogram numerical; lab 8.

<!-- worked: id=w-hc type=numerical -->
**Worked: single linkage by hand.** *Q. Points on a line: A = 1, B = 2, C = 6, D = 7, E = 15. Merge with single linkage, giving each merge and its height.*

**Answer layout.**

```text
Distance matrix (1) → each merge: the two closest clusters and the height (2) → update the matrix with the min rule (1) → the dendrogram, and the cut for 2 or 3 clusters (1).
```

<!-- engine: stats do=hclust linkage=single
name, x
A, 1
B, 2
C, 6
D, 7
E, 15
-->

<!-- engine-out: engine-83 (made by scripts/us_engine.py; do not edit) -->
Euclidean distances:

|  | A | B | C | D | E |
|---|---|---|---|---|---|
| A | 0 |  |  |  |  |
| B | 1 | 0 |  |  |  |
| C | 5 | 4 | 0 |  |  |
| D | 6 | 5 | 1 | 0 |  |
| E | 14 | 13 | 9 | 8 | 0 |

**Single linkage**: the distance between two clusters is the smallest distance between their points. Merge the closest pair, again and again:

| Step | Merge | with | at height |
|---|---|---|---|
| 1 | {A} | {B} | 1 |
| 2 | {C} | {D} | 1 |
| 3 | {A, B} | {C, D} | 4 |
| 4 | {A, B, C, D} | {E} | 8 |

The heights are the levels of the dendrogram's joins; cutting it between two heights gives that many clusters.
<!-- /engine-out -->

Cut between heights 4 and 8 and there are two clusters, {A, B, C, D} and {E}: E is the outlier. Cut between 1 and 4 and there are three, {A, B}, {C, D}, {E}.

<!-- remember: id=link kind=pairs hook="Closest Chains, Farthest Compact" -->
> **Remember: single against complete linkage** · *Closest Chains, Farthest Compact*
>
> - **Single linkage** — distance of the **closest** pair; tends to form long **chains**
> - **Complete linkage** — distance of the **farthest** pair; gives **compact**, round clusters

### What goes wrong

**Unscaled inputs**: the input with the biggest numbers decides the clusters. **Clusters that are not round**: k-means cuts a ring or a crescent wrongly; use DBSCAN, which grows clusters by density. **Reading the clusters as truths**: k-means will return k groups from random noise; check that the groups mean something.

**Check yourself**

<!-- q: idea=kmeans type=apply mirrors=w-km -->
1. Points 1, 2, 3, 10, 11 on a line, k = 2, starting centroids 1 and 11. Run k-means to convergence.

<details>
<summary>Answer</summary>

Assign: {1, 2, 3} to 1, {10, 11} to 11. Update: centroids 2 and 10.5. Reassign: nothing moves. Final clusters {1, 2, 3} and {10, 11}; WCSS = 2 + 0.5 = **2.5**.

</details>

<!-- q: idea=hierarchical-clustering type=decide mirrors=w-hc wrong="single and complete linkage always agree" -->
2. In the worked example, at what height does complete linkage merge {A, B} with {C, D}?

<details>
<summary>Answer</summary>

Complete linkage uses the farthest pair: A to D = 6. (Single linkage merged them at 4, the B to C distance.)

</details>

## 8.2 Association rules

### People who bought this also bought

A shop has thousands of bills. Which items go together? **Association rules** answer that with three numbers and an algorithm that avoids checking every possible itemset.

<!-- define: id=apriori official="Apriori algorithm" aka="association rules, market basket analysis, support, confidence, lift, frequent itemset, itemset" -->
> **Apriori algorithm** · an algorithm that finds all **frequent itemsets** (support at least minsup) level by level, using the **Apriori property**: every subset of a frequent itemset is frequent, so a candidate with an infrequent subset is pruned without counting.
>
> **Background.** For a rule $A \Rightarrow B$: **support** $= P(A \cup B)$, the fraction of transactions with both; **confidence** $= \frac{\text{support}(A \cup B)}{\text{support}(A)} = P(B \mid A)$; **lift** $= \frac{\text{confidence}}{\text{support}(B)}$: above 1, buying A makes B more likely. Steps: count 1-itemsets, keep the frequent ($L_1$); join $L_{k}$ with itself to make candidates $C_{k+1}$, prune any with an infrequent subset, count, keep $L_{k+1}$; stop when nothing is left; then form rules with confidence at least minconf.
>
> **Example.** Below.
>
> **Not to be confused with.** Causation: a high-lift rule says the items go together, not that one causes the other.
>
> **Used for.** The Apriori numericals; recommendations and shelf layout.

<!-- formula: id=assoc-f explore=assoc -->
> **Formula: support, confidence and lift**
>
> $$\text{conf}(A \Rightarrow B) = \frac{\text{supp}(A \cup B)}{\text{supp}(A)}, \qquad \text{lift}(A \Rightarrow B) = \frac{\text{conf}(A \Rightarrow B)}{\text{supp}(B)}$$
>
> - $\text{supp}(X)$: the fraction of transactions that contain every item of $X$
>
> **When.** Scoring a rule after the frequent itemsets are found.

<!-- explore: id=assoc title="Scoring one rule A ⇒ B"
in: N = 5 [1..1000 step 1] "transactions"; nA = 4 [0..1000 step 1] "containing A"; nB = 4 [0..1000 step 1] "containing B"; nAB = 3 [0..1000 step 1] "containing both"
out: supp = nAB/N "support" fmt=.3f; conf = nAB/nA "confidence" fmt=.3f; lift = (nAB/nA)/(nB/N) "lift" fmt=.3f
plot: bar [nA/N, nB/N, nAB/N] labels="A, B, A and B"
axis: ylabel="support" y=0..1
check: conf tol=0.002
-->

![Scoring one rule A ⇒ B](fig/08-unsupervised/assoc.x.svg)

*Figure: Scoring one rule A ⇒ B. With transactions = 5, containing A = 4, containing B = 4, containing both = 3: support = 0.600; confidence = 0.750; lift = 0.938.*

<!-- worked: id=w-ap type=numerical -->
**Worked: Apriori by hand.** *Q. Five bills; minimum support 60% (3 bills), minimum confidence 70%. Find the frequent itemsets and the strong rules.*

**Answer layout.**

```text
C1 counts → L1 (1) → C2 by joining, counts → L2 (1) → C3 with pruning → L3 (1) → rules with confidence, kept or dropped (2).
```

<!-- engine: stats do=apriori minsup=0.6 minconf=0.7 steps=ap-shop
T1: bread, milk
T2: bread, diaper, beer, eggs
T3: milk, diaper, beer, cola
T4: bread, milk, diaper, beer
T5: bread, milk, diaper, cola
-->

<!-- engine-out: ap-shop (made by scripts/us_engine.py; do not edit) -->
**C1 → L1** (keep support count ≥ 3):

| Itemset | Support count | Frequent? |
|---|---|---|
| beer | 3 | yes |
| bread | 4 | yes |
| cola | 2 | no |
| diaper | 4 | yes |
| eggs | 1 | no |
| milk | 4 | yes |

**C2 → L2** (keep support count ≥ 3):

| Itemset | Support count | Frequent? |
|---|---|---|
| beer, bread | 2 | no |
| beer, diaper | 3 | yes |
| beer, milk | 2 | no |
| bread, diaper | 3 | yes |
| bread, milk | 3 | yes |
| diaper, milk | 3 | yes |

**C3 → L3** (keep support count ≥ 3):

| Itemset | Support count | Frequent? |
|---|---|---|
| bread, diaper, milk | 2 | no |

**Rules** from the frequent itemsets (keep confidence ≥ 0.7): support = count(X ∪ Y)/N, confidence = count(X ∪ Y)/count(X), lift = confidence / support(Y).

| Rule X → Y | Support | Confidence | Lift | Strong? |
|---|---|---|---|---|
| {beer} → {diaper} | 3/5 = 0.6 | 3/3 = 1 | 1.25 | yes |
| {diaper} → {beer} | 3/5 = 0.6 | 3/4 = 0.75 | 1.25 | yes |
| {bread} → {diaper} | 3/5 = 0.6 | 3/4 = 0.75 | 0.9375 | yes |
| {diaper} → {bread} | 3/5 = 0.6 | 3/4 = 0.75 | 0.9375 | yes |
| {bread} → {milk} | 3/5 = 0.6 | 3/4 = 0.75 | 0.9375 | yes |
| {milk} → {bread} | 3/5 = 0.6 | 3/4 = 0.75 | 0.9375 | yes |
| {diaper} → {milk} | 3/5 = 0.6 | 3/4 = 0.75 | 0.9375 | yes |
| {milk} → {diaper} | 3/5 = 0.6 | 3/4 = 0.75 | 0.9375 | yes |

![Animation in 8 steps: Frequent itemsets, level by level. It starts with keep {beer} and ends with keep {diaper, milk}: Support 3 of 5 transactions: frequent, so L2 keeps it and its supersets are worth counting.](fig/08-unsupervised/ap-shop.gif)
<!-- /engine-out -->

Eight rules pass minconf, but read the lift column: six of them have lift 0.94, below 1, because bread, milk and diaper are each on 4 of 5 bills anyway. Only beer and diaper genuinely go together (lift 1.25). A full answer says so.

### From itemsets to rules

The frequent itemsets are only half the answer; the exam marks are in the rules. A frequent itemset of size k gives $2^k - 2$ candidate rules (every non-empty proper subset as the left side). For {diaper, beer} that is two: diaper ⇒ beer and beer ⇒ diaper. Both have the same support, but confidence divides by the support of the *left* side, so they can differ: if diapers are on 4 bills and beer on 3, with both on 3, then beer ⇒ diaper has confidence 3/3 = 1 while diaper ⇒ beer has 3/4 = 0.75. Always write the rule's direction and compute its own confidence.

For a large itemset you need not try every split. Within one itemset, moving items from the left side to the right can only lower confidence (the denominator's support can only rise), so once a rule fails minconf, every rule with a smaller left side from that itemset fails too. That is the Apriori idea again, applied to rules.

Apriori scans the data once per level, which is slow on big data. **FP-growth** compresses the transactions into a prefix tree (an FP-tree) in two scans and mines itemsets from the tree without generating candidates; it finds the same itemsets faster. An exam that asks to "compare Apriori with FP-growth" wants exactly that: candidates and many scans against a compressed tree and two scans.

<!-- remember: id=apr kind=sequence hook="Count, Keep, Join, Prune" -->
> **Remember: one level of Apriori** · *Count, Keep, Join, Prune*
>
> 1. **C**ount the support of each candidate
> 2. **K**eep those at or above minsup: the frequent set Lₖ
> 3. **J**oin Lₖ with itself to make candidates of size k + 1
> 4. **P**rune any candidate that has an infrequent subset, then count again

### What goes wrong

**Confidence without lift**: if 90% of bills have milk, every rule "X ⇒ milk" has high confidence; lift shows whether X matters. **minsup too low**: the candidates explode. **Forgetting to prune**: the Apriori property is the algorithm's whole saving; an answer that counts a pruned candidate loses the step mark. **Rules from rare items**: with a very low minsup, a pair seen on two bills out of a million can show a lift of 1,000 by chance; demand enough support before trusting a lift. **Mixing up the direction**: support is symmetric, confidence and the rule are not.

**Check yourself**

<!-- q: idea=apriori type=apply mirrors=w-ap -->
1. Of 200 bills, 50 have tea, 80 have biscuits and 40 have both. Find the support, confidence and lift of tea ⇒ biscuits.

<details>
<summary>Answer</summary>

Support = 40/200 = **0.2**; confidence = 40/50 = **0.8**; lift = 0.8/(80/200) = **2**.

</details>

<!-- q: idea=apriori type=explain wrong="Apriori counts every possible itemset" -->
2. State the Apriori property and how it saves work.

<details>
<summary>Answer</summary>

Every subset of a frequent itemset is frequent; equivalently, a superset of an infrequent itemset is infrequent. So any candidate with an infrequent subset is dropped without counting it.

</details>

## 8.3 Big data analytics

### When the data will not fit

Everything so far fits on one laptop. This section is about data that does not: too large to store on one machine, arriving too fast to process later, or too varied for one table. The maths is the same; what changes is *where* the computation runs and *how often* the model sees each point.

<!-- define: id=big-data official="Big data" aka="5 Vs, volume, velocity, variety, veracity, Hadoop, HDFS, MapReduce, Spark" -->
> **Big data** · data whose **volume**, **velocity** or **variety** is too great for a single machine and conventional tools, handled by spreading storage and computation across a cluster.
>
> **Background.** The five Vs add **veracity** (how trustworthy) and **value** (what it is worth). **HDFS** splits files into blocks (128 MB by default) stored on many machines, each block **replicated** (3 copies by default) so a failed disk loses nothing. **MapReduce** processes it in three phases: **map** (each machine turns its records into key-value pairs), **shuffle** (pairs with the same key go to the same machine), **reduce** (combine each key's values). **Spark** keeps intermediate data in memory and is much faster for iterative ML.
>
> **Example.** Word count: map emits (word, 1) for each word; shuffle groups by word; reduce sums.
>
> **Not to be confused with.** A large spreadsheet: a million rows fits in memory; big data means the computation itself must be distributed.
>
> **Used for.** The big data theory questions in Module 7.

<!-- code: id=mapreduce check="python3 mapreduce.py" -->
```python
from collections import defaultdict
docs = ["data science uses data", "big data needs big clusters", "science of data"]
# map: each document becomes (word, 1) pairs
pairs = [(w, 1) for d in docs for w in d.split()]
# shuffle: group the pairs by key
groups = defaultdict(list)
for w, one in pairs:
    groups[w].append(one)
# reduce: combine each key's values
counts = {w: sum(v) for w, v in groups.items()}
print(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
```
```text
[('data', 4), ('big', 2), ('science', 2), ('clusters', 1)]
```

<!-- define: id=online-learning official="Online learning" aka="stochastic gradient descent, SGD, mini-batch, streaming, incremental learning" -->
> **Online learning** · updating a model one example (or one small **mini-batch**) at a time as data arrive, instead of fitting on the whole data set at once.
>
> **Background.** **Stochastic gradient descent (SGD)** uses the gradient of one example: $w \leftarrow w - \eta\,\nabla L(w; x_i, y_i)$. Each step is cheap and noisy, so it suits data too large to hold and streams that never end; a learning rate that shrinks over time ($\eta_t = \eta_0/t$, say) settles it. The running mean is the simplest online algorithm: $\bar x_n = \bar x_{n-1} + \frac{x_n - \bar x_{n-1}}{n}$.
>
> **Example.** A spam filter that updates its weights after every email a user marks.
>
> **Not to be confused with.** Batch gradient descent (§6.2), which averages the gradient over all the data before each step.
>
> **Used for.** Streaming data; training on data too large for memory.

<!-- explore: id=sgd title="Online learning: a running mean that never stores the data"
in: v = [62, 70, 55, 81, 66, 74, 59, 77] "values arriving one by one"
out: m = mean(v) "running mean after all values" fmt=.3f; n = len(v) "values seen" fmt=.0f
plot: line seq(1, len(v)) v label="value" cls=blue
plot: hline m label="mean"
axis: xlabel="arrival" ylabel="value"
check: m tol=0.01
-->

![Online learning: a running mean that never stores the data](fig/08-unsupervised/sgd.x.svg)

*Figure: Online learning: a running mean that never stores the data. running mean after all values = 68.000; values seen = 8.*

<!-- worked: id=w-sgd type=numerical -->
**Worked: two steps of SGD.** *Q. Fit ŷ = wx by SGD on squared loss L = ½(wx − y)², starting at w = 0 with η = 0.1. The examples arrive as (x, y) = (1, 2), then (2, 4). Give w after each.*

**Answer layout.**

```text
The gradient of one example, ∂L/∂w = (wx − y)x (1) → step 1: prediction, error, gradient, new w (2) → step 2 the same (1) → where w is heading and why (1).
```

Step 1: prediction 0, error 0 − 2 = −2, gradient −2 × 1 = −2, w = 0 − 0.1(−2) = **0.2**. Step 2: prediction 0.2 × 2 = 0.4, error 0.4 − 4 = −3.6, gradient −3.6 × 2 = −7.2, w = 0.2 + 0.72 = **0.92**. The true slope is 2 (y = 2x); each example pulls w towards it, by an amount proportional to the error. The model never needed the two examples at once.

### Batch, mini-batch and online, side by side

The three ways to run gradient descent differ only in how many examples feed each step. **Batch** uses all n: a smooth, exact step, but one full pass over the data per step, impossible when the data sit on a hundred machines or keep arriving. **Online (SGD)** uses one: n cheap, noisy steps per pass, and it can start learning before the data have finished arriving. **Mini-batch** uses a few dozen to a few hundred: steps smooth enough to be stable, cheap enough to be many, and sized to fill a GPU; it is how every neural network in chapter 7 is trained in practice. When data drift (a spam filter as spammers change tactics), online learning has a second advantage: with a constant learning rate it keeps adapting, weighting recent examples more, where a batch model goes stale until it is retrained.

### Hadoop against Spark

| Point | Hadoop MapReduce | Spark |
|---|---|---|
| Intermediate data | written to disk after every step | kept in memory |
| Iterative ML (many passes) | slow: a disk round-trip each pass | fast: up to 100× for some jobs |
| Programming | map and reduce functions | high-level operations on distributed tables; MLlib for ML |
| Fault tolerance | replicated blocks on HDFS | rebuilds lost partitions from their recorded lineage |

Both usually store data on HDFS. Gradient descent, k-means and every algorithm in this book that repeats a step until it converges suits Spark; one huge pass of counting suits either.

<!-- remember: id=fivev kind=list hook="Vast Velocity Varies Very Valuably" -->
> **Remember: the five Vs** · *Vast Velocity Varies Very Valuably*
>
> 1. **V**olume: too large to store on one machine
> 2. **V**elocity: arrives too fast to process later
> 3. **V**ariety: tables, text, images, logs together
> 4. **V**eracity: of uncertain quality
> 5. **V**alue: worth something only if analysed

### What goes wrong

**A cluster for small data**: Spark on 100 MB is slower than pandas. **Skewed keys in MapReduce**: if one key holds half the pairs, one reducer does half the work. **SGD with a fixed large learning rate** never settles; let η shrink.

**Check yourself**

<!-- q: idea=big-data type=recall -->
1. Describe the three phases of MapReduce for counting words.

<details>
<summary>Answer</summary>

Map: each record becomes (word, 1) pairs. Shuffle: pairs with the same word go to the same reducer. Reduce: sum each word's ones.

</details>

<!-- q: idea=online-learning type=apply mirrors=w-sgd wrong="online learning must store all past data" -->
2. A running mean is 70 after 9 values. The 10th value is 80. Find the new mean without the old values.

<details>
<summary>Answer</summary>

70 + (80 − 70)/10 = **71**.

</details>

## 8.4 Practice

<!-- q: idea=kmeans type=build mirrors=w-km -->
**Task 1 (build).** Six points (1, 1), (1.5, 2), (3, 4), (5, 7), (3.5, 5), (4.5, 5). Run k-means with k = 2 from centroids (1, 1) and (5, 7), showing each assignment and update, and give the final WCSS.

<!-- checklist: id=km-build -->
- [ ] Every distance is Euclidean and shown, or the nearer centroid is justified.
- [ ] The first assignment is {(1, 1), (1.5, 2), (3, 4)} and {(5, 7), (3.5, 5), (4.5, 5)}.
- [ ] New centroids are (1.83, 2.33) and (4.33, 5.67).
- [ ] The second assignment changes nothing, so the run stops.
- [ ] WCSS is the sum of squared distances to the final centroids.

<details>
<summary>Answer</summary>

Converges after one update. Centroids (1.833, 2.333) and (4.333, 5.667). WCSS: cluster 1: 2.472 + 0.222 + 4.139 = 6.833; cluster 2: 2.222 + 1.139 + 0.472 = 3.833; total **10.667**.

</details>

<!-- q: idea=apriori type=apply mirrors=w-ap -->
**Task 2.** Four bills: {A, B, C}, {A, B}, {A, C}, {B, C}. Minimum support 50%. Find L₁ and L₂, and explain why {A, B, C} is not frequent.

<details>
<summary>Answer</summary>

L₁: A 3, B 3, C 3 (all 75%). L₂: AB 2, AC 2, BC 2 (all 50%). {A, B, C} survives pruning (all its pairs are frequent) but appears in only 1 bill: 25% < 50%.

</details>

<!-- q: idea=hierarchical-clustering type=apply unseen="villages" mirrors=w-hc -->
**Task 3 (unseen).** A district wants to place two health camps for five villages along a highway at km 0, 3, 4, 12 and 13. (a) Cluster them with complete linkage and give the merge heights. (b) Where would you put the two camps? (c) Would single linkage change the answer here?

<details>
<summary>Answer</summary>

(a) {3, 4} at 1, {12, 13} at 1; then {0} joins {3, 4} at 4 (complete: 0 to 4); finally both groups at 13. (b) Two clusters {0, 3, 4} and {12, 13}: camps near their centres, about km 2.3 and km 12.5. (c) Single linkage merges {0} with {3, 4} at 3 instead of 4 and the last merge at 8, but the two clusters are the same.

</details>

<!-- q: idea=kmeans type=apply mirrors=w-km -->
**Task (code).** Write k-means in Python from scratch (no library) for the eight students on (hours, marks) with k = 2 and starting centroids Ana and Dev, and print the clusters and WCSS.

<details>
<summary>Answer</summary>

<!-- code: id=ch8-kmeans check="python3 ch8-kmeans.py" -->
```python
pts = {"Ana": (2, 45), "Bikram": (3, 50), "Chitra": (4, 58), "Dev": (5, 55),
       "Esha": (6, 66), "Farhan": (7, 70), "Gopal": (8, 74), "Hema": (9, 82)}
cent = [pts["Ana"], pts["Dev"]]
d2 = lambda p, c: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
while True:
    groups = [[], []]
    for name, p in pts.items():
        groups[min((0, 1), key=lambda j: d2(p, cent[j]))].append(name)
    new = [tuple(sum(pts[n][i] for n in g) / len(g) for i in (0, 1)) for g in groups]
    if new == cent:
        break
    cent = new
wcss = sum(d2(pts[n], cent[j]) for j, g in enumerate(groups) for n in g)
print(groups, [tuple(round(v, 2) for v in c) for c in cent], round(wcss, 2))
```
```text
[['Ana', 'Bikram', 'Chitra', 'Dev'], ['Esha', 'Farhan', 'Gopal', 'Hema']] [(3.5, 52.0), (7.5, 73.0)] 248.0
```

</details>
