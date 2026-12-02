# Data Science and Data Analytics: from first principles to exam mastery
for: a B.Tech CST student taking OECCS701G who knows school maths and a little Python, and wants to understand every formula, compute every exam numerical by hand, and run it in Python
run: python
kind: system
standard: 3
stages: Foundations = 1, 2; Inference = 3; Models = 4, 5; Learning = 6, 7, 8; Deciding = 9; The exam = 10

### 1 The maths you need
can: read Σ notation and compute a sum, a mean and a weighted average by hand
can: differentiate a sum of squares and set it to zero to find a minimum
can: multiply small matrices and say what a transpose and an inverse do
can: use the rules of probability: complement, addition, multiplication, Bayes
1.1 Sums, means and why squares | teaches: sigma-notation, weighted-mean | for: every formula of this book, which is written with Σ
1.2 Finding the bottom of a curve: derivatives | teaches: derivative, least-squares-idea | for: deriving least squares, gradient descent and logistic regression
1.3 Vectors, matrices and probability rules | teaches: matrix, probability-rules, bayes-rule | for: multiple regression, naive Bayes and every classifier
1.4 Practice | practice

### 2 Describing data and distributions
can: compute mean, median, mode, variance, standard deviation and quartiles for raw and grouped data
can: read a histogram and a box plot and name the shape of a distribution
can: use the binomial, Poisson and normal distributions, with z-scores
2.1 Centre and spread | teaches: mean-median-mode, variance, quartiles | for: the descriptive-statistics numericals (Module 1, lab 2)
2.2 Distributions: binomial, Poisson, normal | teaches: random-variable, binomial, poisson, normal, z-score | for: probabilities, z-scores and every test in chapter 3
2.3 Practice | practice

### 3 Inference: hypothesis tests
can: state H0 and H1, choose a test, compute its statistic and p-value, and decide
can: run one-sample, two-sample and paired t-tests, the chi-square test of independence, and a permutation test
can: explain type I and type II errors and what a p-value is and is not
3.1 The logic of a test | teaches: hypothesis-test, p-value, type-errors | for: every inference question
3.2 t-tests, chi-square and permutation tests | teaches: t-test, chi-square-test, permutation-test | for: the Module 2 numericals and lab 3
3.3 Practice | practice

### 4 Regression and ANOVA
can: derive the least-squares line and compute it from a table of sums
can: interpret slope, intercept, R² and residuals, and fit a multiple regression with matrices
can: compute one-way ANOVA and read its F test
4.1 The least-squares line | teaches: simple-regression, r-squared, correlation | for: the regression numericals (Module 3, lab 4)
4.2 Multiple regression and ANOVA | teaches: multiple-regression, anova | for: the matrix form and the ANOVA table
4.3 Practice | practice

### 5 Machine learning: regression and nearest neighbours
can: say how a model-based method differs from an algorithmic one, and what training and test data are for
can: explain why Ridge and Lasso shrink coefficients, and when Lasso sets one to zero
can: classify and predict with k-nearest neighbours by hand
5.1 Learning from data: OLS, Ridge and Lasso | teaches: model-vs-algorithm, regularisation, ridge, lasso | for: Module 4 theory and lab 5
5.2 k-nearest neighbours | short | teaches: knn | for: the KNN numericals
5.3 Practice | practice

### 6 Classification and model validation
can: explain the bias-variance trade-off and choose a validation scheme
can: compute logistic regression predictions, a confusion matrix and its metrics
can: split a decision tree by information gain, and explain LDA, QDA and SVM
6.1 Bias, variance and validation | teaches: bias-variance, cross-validation | for: choosing and validating a model (Module 5, lab 6)
6.2 Logistic regression, LDA and QDA | teaches: logistic-regression, confusion-matrix, lda | for: the classification numericals and the logistic derivation
6.3 Trees and support vector machines | teaches: decision-tree, svm | for: tree-splitting numericals and SVM theory
6.4 Practice | practice

### 7 Ensembles and neural networks
can: explain bagging, boosting and random forests, and run one round of AdaBoost
can: compute a neuron's output and one step of backpropagation
7.1 Bagging, boosting and random forests | teaches: bagging, boosting, random-forest | for: the ensemble questions and lab 7
7.2 Neural networks and deep learning | teaches: neural-network, backpropagation | for: neural network numericals and deep learning theory
7.3 Practice | practice

### 8 Unsupervised learning and big data
can: run k-means and hierarchical clustering by hand
can: find frequent itemsets and rules with Apriori
can: name the challenges of big data and how Spark MLlib and online learning meet them
8.1 Clustering | teaches: kmeans, hierarchical-clustering | for: clustering numericals (lab 8)
8.2 Association rules | teaches: apriori | for: Apriori numericals
8.3 Big data analytics | teaches: big-data, online-learning | for: the big data theory questions
8.4 Practice | practice

### 9 Prescriptive analytics and Bayesian learning
can: design an experiment, and explain active and reinforcement learning
can: update a belief with Bayes' rule and read a graphical model
9.1 Designed experiments, active and reinforcement learning | teaches: experiment-design, active-learning, reinforcement-learning | for: Module 8 theory and lab 9
9.2 Bayesian learning and graphical models | teaches: bayesian-inference, naive-bayes, graphical-model | for: the Bayesian questions (CO4)
9.3 Practice | practice

### 10 The exam
can: write any 1-, 5- or 15-mark answer of this course in the examiner's layout
10.1 The paper and its frames | teaches: exam-blueprint | for: planning the paper and writing each kind of answer
10.2 Mock paper A | practice
10.3 Mock paper B | practice
