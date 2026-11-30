r"""Insert a 'where:' legend that defines every symbol of every formula in the book.
Keyformula legends go inside the box (before \end{keyformula}); legends for other displays and
formula tables go right after them. Idempotent: already-annotated spots are skipped."""
import re

def L(items, cols=2):
    body = "\n".join(r"  \item[{%s}] \parbox[t]{\linewidth}{\raggedright %s}" % (s, m) for s, m in items)
    return "\\begin{wherelist}[%d]\n%s\n\\end{wherelist}\n" % (cols, body)

# ---------------------------------------------------------------- key formula boxes
KF = {
"ch01": [
  L([(r"$z$", r"standardised value (z-score)"), (r"$x$", r"original value of the feature"),
     (r"$\mu$", r"mean (``mu'') of the feature, from training data"), (r"$\sigma$", r"standard deviation (``sigma'') of the feature"),
     (r"$x'$", r"min–max scaled value, between 0 and 1"), (r"$x_{\min}$", r"smallest value of the feature"),
     (r"$x_{\max}$", r"largest value of the feature")]),
],
"ch02": [
  L([(r"$y$", r"output: the value on the vertical axis"), (r"$x$", r"input: the value on the horizontal axis"),
     (r"$m$", r"slope (how steep the line is)"), (r"$c$", r"intercept (where the line crosses the $y$-axis)"),
     (r"$\hat y$", r"predicted output (``y-hat'')"), (r"$w$", r"weight — the ML name for the slope"),
     (r"$b$", r"bias — the ML name for the intercept")]),
  L([(r"$\mathbf{w}$", r"vector (list) of weights $[w_1,\dots,w_d]$; bold = vector"), (r"$\mathbf{x}$", r"vector of one example's feature values"),
     (r"$w_j,\ x_j$", r"the $j$-th weight and the $j$-th feature"), (r"$d$", r"number of features"),
     (r"$\cdot$", r"dot product: multiply pairs, then add"), (r"$\sum_{j=1}^{d}$", r"add up the terms for $j = 1, 2, \dots, d$"),
     (r"$\dots$", r"``and so on'' up to the last term")]),
  L([(r"$\mu$", r"mean (average)"), (r"$\sigma^2$", r"variance: average squared distance from the mean"),
     (r"$\sigma$", r"standard deviation: typical distance from the mean"), (r"$n$", r"number of values"),
     (r"$x_i$", r"the $i$-th value"), (r"$\sum_{i=1}^{n}$", r"add up over all $n$ values"),
     (r"$\sqrt{\ }$", r"square root")]),
  L([(r"$w_{\text{old}}$", r"the weight before this step"), (r"$w_{\text{new}}$", r"the weight after one downhill step"),
     (r"$\alpha$", r"learning rate (``alpha''): the step size"), (r"$J$", r"the cost function (how wrong the model is)"),
     (r"$\frac{\partial J}{\partial w}$", r"slope of $J$ when only $w$ changes (partial derivative)"),
     (r"$\partial$", r"``partial'': other inputs are held fixed")]),
  L([(r"$\mathbf{a},\mathbf{b}$", r"the two points (vectors of features)"), (r"$a_j,\ b_j$", r"their values for feature $j$"),
     (r"$\sum_j$", r"add up over all features"), (r"$|\cdot|$", r"absolute value: drop any minus sign"),
     (r"$\sqrt{\ }$", r"square root")]),
],
"ch03": [
  L([(r"$\hat y$", r"the model's prediction"), (r"$x$", r"the input feature"),
     (r"$w$", r"weight = slope of the line"), (r"$b$", r"bias = intercept of the line")]),
  L([(r"$J(w,b)$", r"cost of the line with slope $w$ and intercept $b$"), (r"$n$", r"number of training examples"),
     (r"$i$", r"index of an example ($1$ to $n$)"), (r"$\hat y_i$", r"prediction for example $i$"),
     (r"$y_i$", r"true value for example $i$"), (r"$x_i$", r"feature value of example $i$"),
     (r"$\sum_{i=1}^{n}$", r"add up over all examples"), (r"$\frac{1}{2n}$", r"average, halved so the derivative is tidy"),
     (r"$(\cdot)^2$", r"square of the error")]),
  L([(r"$w$", r"best slope"), (r"$b$", r"best intercept"),
     (r"$x_i,\ y_i$", r"feature and true value of example $i$"), (r"$\bar x$", r"mean of all $x$ values (``x-bar'')"),
     (r"$\bar y$", r"mean of all $y$ values"), (r"$\sum$", r"add up over all examples")]),
  L([(r"$\frac{\partial J}{\partial w}$", r"slope of the cost in the $w$ direction"), (r"$\frac{\partial J}{\partial b}$", r"slope of the cost in the $b$ direction"),
     (r"$n$", r"number of examples"), (r"$\hat y_i - y_i$", r"error on example $i$ (guess minus truth)"),
     (r"$x_i$", r"feature value of example $i$")]),
  L([(r"$\hat y$", r"prediction for one example"), (r"$x_1,\dots,x_d$", r"the $d$ features of that example"),
     (r"$w_1,\dots,w_d$", r"one weight per feature"), (r"$d$", r"number of features"),
     (r"$b$", r"bias (intercept)"), (r"$\mathbf{w},\ \mathbf{x}$", r"the weights and features as vectors"),
     (r"$\hat{\mathbf{y}}$", r"vector of predictions for all $n$ rows"), (r"$X$", r"data matrix: $n$ rows (examples) $\times$ $d$ columns (features)")]),
  L([(r"$\hat y$", r"prediction"), (r"$x$", r"the single input feature"),
     (r"$x^2, x^3,\dots$", r"powers of $x$, used as extra features"), (r"$w_1,\dots,w_d$", r"one weight per power"),
     (r"$d$", r"degree: the highest power used"), (r"$b$", r"bias (intercept)")]),
  L([(r"$J$", r"the regularised cost"), (r"MSE", r"mean squared error of the predictions"),
     (r"$\lambda$", r"penalty strength (``lambda''; \code{alpha} in scikit-learn)"), (r"$w_j$", r"the $j$-th weight (the bias is not penalised)"),
     (r"$\sum_j$", r"add up over all weights"), (r"$w_j^2$", r"squared weight (L2 penalty)"),
     (r"$|w_j|$", r"absolute value of the weight (L1 penalty)"), (r"$\lambda_1,\lambda_2$", r"strengths of the L1 and L2 parts")]),
],
"ch04": [
  L([(r"$\sigma(z)$", r"sigmoid output, always between 0 and 1"), (r"$z$", r"the input score (any real number)"),
     (r"$e$", r"Euler's number, $\approx 2.718$"), (r"$e^{-z}$", r"$e$ raised to the power $-z$")]),
  L([(r"$z$", r"the score, also called the log-odds"), (r"$\mathbf{w}$", r"vector of weights"),
     (r"$\mathbf{x}$", r"vector of features"), (r"$b$", r"bias"),
     (r"$\hat p$", r"predicted probability of class 1"), (r"$P(y=1\mid\mathbf{x})$", r"probability the label is 1, given the features"),
     (r"$\mid$", r"``given''"), (r"$\sigma$", r"the sigmoid function")]),
  L([(r"$L$", r"loss for one example"), (r"$y$", r"true label: 0 or 1"),
     (r"$\hat p$", r"predicted probability of class 1"), (r"$\ln$", r"natural logarithm"),
     (r"$J$", r"cost = average loss over the data"), (r"$n$", r"number of examples"),
     (r"$y_i,\ \hat p_i$", r"label and prediction of example $i$")]),
  L([(r"$\frac{\partial J}{\partial w_j}$", r"slope of the cost for weight $j$"), (r"$\frac{\partial J}{\partial b}$", r"slope of the cost for the bias"),
     (r"$n$", r"number of examples"), (r"$\hat p_i - y_i$", r"error on example $i$"),
     (r"$x_{ij}$", r"value of feature $j$ in example $i$")]),
  L([(r"$K$", r"number of classes"), (r"$k$", r"one particular class"),
     (r"$z_k$", r"score of class $k$: $\mathbf{w}_k\cdot\mathbf{x}+b_k$"), (r"$e^{z_k}$", r"$e$ to the power $z_k$ (always positive)"),
     (r"$\sum_{j=1}^{K}$", r"add up over all $K$ classes"), (r"$P(y=k\mid\mathbf{x})$", r"probability of class $k$ given the features"),
     (r"$L$", r"cross-entropy loss"), (r"true class", r"the correct class of this example")]),
],
"ch05": [
  L([(r"$d(\mathbf a,\mathbf b)$", r"distance between points $\mathbf a$ and $\mathbf b$"), (r"$a_j,\ b_j$", r"their values for feature $j$"),
     (r"$d$ (on $\Sigma$)", r"number of features"), (r"$p$", r"the power that picks the distance type"),
     (r"$|\cdot|$", r"absolute value"), (r"$(\cdot)^{1/p}$", r"the $p$-th root")]),
  L([(r"$\hat y$", r"predicted number"), (r"$k$", r"number of neighbours"),
     (r"$y_i$", r"value of neighbour $i$"), (r"$i\in$ neighbours", r"$i$ runs over the $k$ nearest points"),
     (r"$d_i$", r"distance to neighbour $i$"), (r"$1/d_i$", r"vote weight: closer = bigger")]),
],
"ch06": [
  L([(r"$A$", r"the hypothesis (e.g. ``spam'', ``sick'')"), (r"$B$", r"the clue or evidence (e.g. a word, a positive test)"),
     (r"$P(A\mid B)$", r"posterior: belief in $A$ after seeing $B$"), (r"$P(B\mid A)$", r"likelihood: chance of the clue if $A$ is true"),
     (r"$P(A)$", r"prior: belief in $A$ before the clue"), (r"$P(B)$", r"evidence: overall chance of the clue"),
     (r"$\mid$", r"``given''")]),
  L([(r"$\hat y$", r"predicted class"), (r"$y$", r"a candidate class"),
     (r"$\arg\max_y$", r"``the $y$ that makes this largest''"), (r"$P(y)$", r"prior probability of class $y$"),
     (r"$x_j$", r"the $j$-th feature"), (r"$P(x_j\mid y)$", r"likelihood of feature $j$ in class $y$"),
     (r"$\prod_{j=1}^{d}$", r"multiply the terms for $j=1,\dots,d$"), (r"$d$", r"number of features")]),
  L([(r"$P(w\mid c)$", r"probability of word $w$ in class $c$"), (r"$w$", r"a word (here not a weight)"),
     (r"$c$", r"a class, e.g. spam or ham"), (r"count$(w,c)$", r"times $w$ appears in class-$c$ training text"),
     (r"$\alpha$", r"smoothing amount, usually 1"), (r"total words in $c$", r"all word occurrences in class $c$"),
     (r"$|V|$", r"vocabulary size: number of distinct words")]),
],
"ch07": [
  L([(r"$H$", r"entropy of the group"), (r"$G$", r"Gini impurity of the group"),
     (r"$K$", r"number of classes"), (r"$k$", r"class index"),
     (r"$p_k$", r"share of the group belonging to class $k$"), (r"$\log_2$", r"logarithm base 2"),
     (r"$\sum_{k=1}^{K}$", r"add up over the classes")]),
  L([(r"Gain", r"information gain of the split"), (r"$H(\text{parent})$", r"entropy before the split"),
     (r"$H(\text{child})$", r"entropy of one child group"), (r"$n_{\text{child}}$", r"examples in that child"),
     (r"$n_{\text{parent}}$", r"examples in the parent"), (r"$\sum_{\text{children}}$", r"add up over the child groups")]),
  L([(r"$n_L,\ n_R$", r"examples sent left / right"), (r"$n$", r"examples at the node"),
     (r"$\text{MSE}_L,\ \text{MSE}_R$", r"mean squared error around the mean of the left / right group")]),
],
"ch08": [
  L([(r"$\mathbf{w}$", r"weight vector (points across the boundary)"), (r"$\mathbf{x}$", r"a point"),
     (r"$b$", r"bias: shifts the boundary"), (r"$\pm 1$", r"the two edges of the street"),
     (r"$\lVert\mathbf{w}\rVert$", r"length of $\mathbf{w}$: $\sqrt{w_1^2+w_2^2+\cdots}$"), (r"$2/\lVert\mathbf{w}\rVert$", r"width of the street (margin)")]),
  L([(r"$\min_{\mathbf{w},b}$", r"choose $\mathbf{w}$ and $b$ to make this smallest"), (r"$\frac12\lVert\mathbf{w}\rVert^2$", r"half the squared length (small = wide street)"),
     (r"$y_i$", r"label of point $i$: $+1$ or $-1$"), (r"$\mathbf{x}_i$", r"the $i$-th training point"),
     (r"$y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$", r"point $i$ is on its own side, outside the street")]),
  L([(r"$C$", r"cost of a mistake (penalty strength)"), (r"$n$", r"number of training points"),
     (r"$\max(0,\cdot)$", r"the larger of 0 and the value"), (r"$1-y_i(\mathbf{w}\cdot\mathbf{x}_i+b)$", r"how far point $i$ intrudes (its hinge loss)"),
     (r"$\mathbf{w},b,y_i,\mathbf{x}_i$", r"as in the hard-margin SVM above")]),
],
"ch09": [
  L([(r"$J$", r"inertia (within-cluster sum of squares)"), (r"$k$", r"number of clusters"),
     (r"$j$", r"cluster index"), (r"$C_j$", r"the set of points in cluster $j$"),
     (r"$\mathbf{x}\in C_j$", r"``each point $\mathbf{x}$ belonging to cluster $j$''"), (r"$\boldsymbol\mu_j$", r"centre (mean) of cluster $j$"),
     (r"$\lVert\mathbf{x}-\boldsymbol\mu_j\rVert^2$", r"squared distance from point to centre")]),
  L([(r"$s$", r"silhouette of one point, from $-1$ to $1$"), (r"$a$", r"mean distance to the other points of its own cluster"),
     (r"$b$", r"mean distance to the points of the nearest other cluster"), (r"$\max(a,b)$", r"the larger of $a$ and $b$")]),
],
"ch10": [
  L([(r"$p$", r"a data point"), (r"$\varepsilon$", r"neighbourhood radius (``epsilon'', \code{eps})"),
     (r"$N_\varepsilon(p)$", r"all points within distance $\varepsilon$ of $p$, itself included"), (r"$|N_\varepsilon(p)|$", r"how many such points"),
     (r"minPts", r"the minimum count for a core point (\code{min\_samples})")]),
],
"ch11": [
  L([(r"cov$(x,y)$", r"covariance of features $x$ and $y$"), (r"$n$", r"number of examples"),
     (r"$x_i,\ y_i$", r"values of example $i$"), (r"$\bar x,\ \bar y$", r"the two means"),
     (r"$n-1$", r"sample correction (divide by $n-1$, not $n$)"), (r"$C$", r"covariance matrix ($d\times d$)"),
     (r"$X_c$", r"centred data matrix (each column minus its mean)"), (r"$^\top$", r"transpose: rows become columns")]),
  L([(r"$C$", r"covariance matrix"), (r"$\mathbf{v}$", r"eigenvector: a direction that is only stretched"),
     (r"$\lambda$", r"eigenvalue: the stretch = variance along $\mathbf{v}$")]),
  L([(r"$Z$", r"compressed data ($n\times k$)"), (r"$X_c$", r"centred data ($n\times d$)"),
     (r"$W_k$", r"top $k$ eigenvectors as columns ($d\times k$)"), (r"$W_k^\top$", r"its transpose"),
     (r"$\hat X$", r"rebuilt (approximate) data"), (r"mean", r"the feature means, added back"),
     (r"$k$", r"number of components kept")]),
  L([(r"EVR$_j$", r"explained variance ratio of component $j$"), (r"$\lambda_j$", r"eigenvalue (variance) of component $j$"),
     (r"$\lambda_1,\dots,\lambda_d$", r"all eigenvalues"), (r"$d$", r"number of original features")]),
],
"ch12": [
  L([(r"$z$", r"weighted sum of the inputs"), (r"$\mathbf{w}$", r"the neuron's weights"),
     (r"$\mathbf{x}$", r"its inputs"), (r"$b$", r"its bias"),
     (r"$a$", r"the neuron's output (activation)"), (r"$g$", r"the activation function (ReLU, sigmoid, \dots)")]),
  L([(r"$l$", r"layer number ($0$ = input layer)"), (r"$^{[l]}$", r"``belongs to layer $l$'' — not a power"),
     (r"$\mathbf{z}^{[l]}$", r"weighted sums of all neurons in layer $l$"), (r"$W^{[l]}$", r"weight matrix of layer $l$ (one row per neuron)"),
     (r"$\mathbf{a}^{[l-1]}$", r"outputs of the previous layer"), (r"$\mathbf{b}^{[l]}$", r"bias vector of layer $l$"),
     (r"$g^{[l]}$", r"activation function of layer $l$"), (r"$\mathbf{a}^{[0]}=\mathbf{x}$", r"the input features")]),
  L([(r"$\boldsymbol\delta^{[l]}$", r"error signal of layer $l$ ($=\partial J/\partial\mathbf{z}^{[l]}$)"), (r"$L$", r"the last (output) layer"),
     (r"$\hat{\mathbf{y}},\ \mathbf{y}$", r"predictions and true labels"), (r"$W^{[l+1]\top}$", r"next layer's weights, transposed (sends error back)"),
     (r"$\odot$", r"multiply element by element"), (r"$g'(\mathbf{z}^{[l]})$", r"slope of the activation at $\mathbf{z}^{[l]}$"),
     (r"$\frac{\partial J}{\partial W^{[l]}}$", r"gradient of the cost for layer $l$'s weights"), (r"$\mathbf{a}^{[l-1]\top}$", r"previous layer's outputs, transposed"),
     (r"$\frac{\partial J}{\partial\mathbf{b}^{[l]}}$", r"gradient for layer $l$'s biases"), (r"$J$", r"the cost (loss)")]),
  L([(r"$w$", r"a weight"), (r"$g$", r"its gradient $\partial J/\partial w$"),
     (r"$\alpha$", r"learning rate"), (r"$\leftarrow$", r"``is replaced by''"),
     (r"$v$", r"velocity: running sum of past gradients"), (r"$\beta$", r"momentum factor (e.g. 0.9)"),
     (r"$m$", r"running average of gradients"), (r"$s$", r"running average of squared gradients"),
     (r"$\beta_1,\beta_2$", r"how slowly $m$ and $s$ forget (0.9, 0.999)"), (r"$\hat m,\ \hat s$", r"$m$ and $s$ corrected for the first steps"),
     (r"$\epsilon$", r"tiny number to avoid dividing by 0 ($10^{-8}$)")]),
],
"ch13": [
  L([(r"CV", r"cross-validation score"), (r"$k$", r"number of folds"),
     (r"$i$", r"fold number"), (r"score$_i$", r"score on fold $i$ (accuracy, $R^2$, \dots)"),
     (r"$\pm$", r"``plus or minus'': the spread across folds")]),
],
"ch14": [
  L([(r"Var(average)", r"variance (jumpiness) of the averaged prediction"), (r"$\sigma^2$", r"variance of one model"),
     (r"$\rho$", r"correlation between two models' predictions (``rho'', 0 to 1)"), (r"$B$", r"number of models (trees)")]),
  L([(r"$m$", r"features tried at each split (\code{max\_features})"), (r"$d$", r"total number of features"),
     (r"$\sqrt{d}$", r"square root of $d$")]),
],
"ch15": [
  L([(r"$m$", r"round number"), (r"$h_m$", r"weak learner (stump) of round $m$"),
     (r"$x_i,\ y_i$", r"example $i$ and its label ($+1$ or $-1$)"), (r"$h_m(x_i)$", r"the stump's prediction for example $i$"),
     (r"$w_i$", r"weight of example $i$ (here not a model weight)"), (r"$\varepsilon_m$", r"weighted error of round $m$"),
     (r"$\sum_{i:\,h_m(x_i)\ne y_i}$", r"add up over the misclassified examples"), (r"$\alpha_m$", r"the stump's say (vote weight)"),
     (r"$\ln$", r"natural logarithm"), (r"$y_ih_m(x_i)$", r"$+1$ if correct, $-1$ if wrong"),
     (r"$Z_m$", r"total of the new weights (to rescale them to 1)")]),
  L([(r"$H(x)$", r"final prediction for input $x$"), (r"$M$", r"number of rounds"),
     (r"sign$(\cdot)$", r"$+1$ if positive, $-1$ if negative"), (r"$\alpha_m,\ h_m$", r"say and stump of round $m$")]),
],
"ch16": [
  L([(r"$F_0(x)$", r"starting model: the same guess for everyone"), (r"$\bar y$", r"mean of the training targets"),
     (r"$m$", r"round (tree) number"), (r"$M$", r"total number of trees"),
     (r"$r_i$", r"residual of example $i$"), (r"$y_i$", r"true value of example $i$"),
     (r"$F_{m-1}(x_i)$", r"current prediction for example $i$"), (r"$h_m$", r"the new small tree"),
     (r"$h_m\approx r$", r"``the tree is trained to predict the residuals''"), (r"$\nu$", r"learning rate (``nu'')"),
     (r"$F_m(x)$", r"the improved model")]),
  L([(r"$r_i$", r"pseudo-residual of example $i$"), (r"$L$", r"the loss function"),
     (r"$F(x_i)$", r"the model's prediction for example $i$"), (r"$\frac{\partial L}{\partial F(x_i)}$", r"slope of the loss with respect to that prediction"),
     (r"$[\cdot]_{F=F_{m-1}}$", r"evaluated at the current model"), (r"$-$", r"minus: we go downhill (negative gradient)")]),
],
"ch17": [
  L([(r"Obj", r"the objective XGBoost minimises"), (r"$n$", r"number of examples"),
     (r"$L(y_i,\hat y_i)$", r"loss on example $i$"), (r"$k$", r"tree index"),
     (r"$f_k$", r"the $k$-th tree"), (r"$\Omega(f)$", r"complexity penalty of a tree (``omega'')"),
     (r"$\gamma$", r"cost per leaf (``gamma'')"), (r"$T$", r"number of leaves in the tree"),
     (r"$\lambda$", r"L2 penalty on leaf values"), (r"$w_j$", r"value (weight) in leaf $j$")]),
  L([(r"$f(x_i)$", r"new tree's output for example $i$"), (r"$\hat y_i$", r"current prediction"),
     (r"$g_i$", r"gradient: first derivative of the loss"), (r"$h_i$", r"Hessian: second derivative (curvature)"),
     (r"$\frac{\partial^2 L}{\partial\hat y_i^2}$", r"how fast the slope itself changes"), (r"$\approx$", r"``approximately equal to''")]),
  L([(r"$w^*$", r"best value for a leaf"), (r"$G$", r"sum of $g_i$ of the examples in the leaf"),
     (r"$H$", r"sum of $h_i$ in the leaf"), (r"$G_L,\ H_L$", r"the same sums in the left child"),
     (r"$G_R,\ H_R$", r"the same sums in the right child"), (r"$\lambda$", r"L2 penalty: makes each step cautious"),
     (r"$\gamma$", r"minimum gain needed to split"), (r"Gain", r"improvement in the objective from the split")]),
],
"ch18": [
  L([(r"$K$", r"number of cross-validation folds"), (r"OOF", r"out-of-fold: predicted by a model that never saw that row")], cols=1),
],
}

# ---------------------------------------------------------------- other displayed equations (insert after the display)
DISP = {
"ch02": [
  (r"\sum_{i=1}^{4} i^2 = 1^2", L([(r"$i$", r"the counter"), (r"$i=1$", r"where the counter starts"),
     (r"$4$", r"where it stops"), (r"$i^2$", r"the term added each time")])),
  (r"P(A\mid B) = \frac{P(A \text{ and } B)}{P(B)}", L([(r"$A,\ B$", r"two events"), (r"$P(A\mid B)$", r"probability of $A$ given that $B$ happened"),
     (r"$P(A\text{ and }B)$", r"probability that both happen"), (r"$P(B)$", r"probability of $B$")])),
  (r"\ln(ab) = \ln a + \ln b", L([(r"$a,\ b$", r"any positive numbers"), (r"$k$", r"any number (a power)"),
     (r"$\ln$", r"natural logarithm (base $e$)")])),
],
"ch03": [
  (r"\mathbf{w} = (X^\top X)^{-1}X^\top\mathbf{y}", L([(r"$\mathbf{w}$", r"all weights (and the bias) as one vector"), (r"$X$", r"data matrix, with an extra column of 1s for the bias"),
     (r"$X^\top$", r"transpose of $X$"), (r"$(\cdot)^{-1}$", r"matrix inverse (the matrix version of dividing)"),
     (r"$\mathbf{y}$", r"vector of true values")])),
],
"ch04": [
  (r"\ln\!\left(\frac{\hat p}{1-\hat p}\right) = \mathbf{w}\cdot\mathbf{x} + b", L([(r"$\hat p$", r"predicted probability of class 1"), (r"$\frac{\hat p}{1-\hat p}$", r"the odds"),
     (r"$\ln$", r"natural logarithm"), (r"$\mathbf{w}\cdot\mathbf{x}+b$", r"the score $z$")])),
],
"ch06": [
  (r"P(y\mid x_1,\dots,x_d) = \frac{P(y)\,P(x_1,\dots,x_d\mid y)}{P(x_1,\dots,x_d)}", L([(r"$y$", r"a class"), (r"$x_1,\dots,x_d$", r"the $d$ features"),
     (r"$P(y\mid x_1,\dots)$", r"posterior: probability of the class given all features"), (r"$P(x_1,\dots\mid y)$", r"joint likelihood of all features in class $y$"),
     (r"$P(y)$", r"prior of the class"), (r"$P(x_1,\dots,x_d)$", r"evidence (same for every class)")])),
  (r"\hat y = \arg\max_y\Big[\ln P(y) + \sum_{j}\ln P(x_j\mid y)\Big]", L([(r"$\ln P(y)$", r"log of the prior"), (r"$\sum_j\ln P(x_j\mid y)$", r"sum of the log-likelihoods of the features"),
     (r"$\arg\max_y$", r"the class with the largest total"), (r"$\hat y$", r"predicted class")])),
],
"ch07": [
  (r"R_\alpha(T) = \text{Error}(T)", L([(r"$T$", r"a (pruned) tree"), (r"$R_\alpha(T)$", r"its penalised score — smaller is better"),
     (r"Error$(T)$", r"the tree's training error"), (r"$\alpha$", r"price per leaf (\code{ccp\_alpha})")])),
],
"ch08": [
  (r"K(\mathbf{a},\mathbf{b}) = \phi(\mathbf{a})\cdot\phi(\mathbf{b})", L([(r"$K$", r"the kernel (a similarity function)"), (r"$\mathbf{a},\mathbf{b}$", r"two points"),
     (r"$\phi$", r"mapping into a bigger feature space (``phi'')"), (r"$\cdot$", r"dot product")])),
  (r"f(\mathbf{x}) = \sum_{i\,\in\,\text{support vectors}}", L([(r"$f(\mathbf{x})$", r"decision score; its sign is the class"), (r"$i\in$ SVs", r"$i$ runs over the support vectors only"),
     (r"$\alpha_i$", r"learned weight of support vector $i$"), (r"$y_i$", r"its label ($\pm1$)"),
     (r"$K(\mathbf{x}_i,\mathbf{x})$", r"similarity of the new point to support vector $i$"), (r"$b$", r"bias")])),
],
"ch15": [
  (r"L = \sum_i e^{-y_i F(x_i)}", L([(r"$L$", r"exponential loss"), (r"$F(x)$", r"ensemble score $\sum_m\alpha_mh_m(x)$"),
     (r"$y_i$", r"label of example $i$ ($\pm1$)"), (r"$e^{-y_iF(x_i)}$", r"small when right and confident, huge when wrong")])),
],
}

# ---------------------------------------------------------------- formula tables (insert after the table's \end{center})
TABLES = {
"ch02": [
  ("\\thead{Rule} & \\thead{Function} & \\thead{Derivative}", L([(r"$c$", r"a constant number"), (r"$n$", r"the power"),
     (r"$f,\ g$", r"two functions"), (r"$f'$", r"derivative (slope) of $f$"), (r"$f(g(x))$", r"``$f$ applied to $g(x)$'' — a function inside a function")])),
  ("\\thead{Metric} & \\thead{Formula} & \\thead{Meaning}", L([(r"$y_i$", r"true value of example $i$"), (r"$\hat y_i$", r"predicted value of example $i$"),
     (r"$\bar y$", r"mean of the true values"), (r"$n$", r"number of examples"), (r"$|\cdot|$", r"absolute value")])),
  ("\\thead{Metric} & \\thead{Formula} & \\thead{Question it answers}", L([(r"TP", r"true positives: positives correctly flagged"), (r"TN", r"true negatives: negatives correctly cleared"),
     (r"FP", r"false positives: false alarms"), (r"FN", r"false negatives: missed positives")])),
],
"ch06": [
  ("\\thead{Flavour} & \\thead{Features are\\dots}", L([(r"$x_j$", r"feature $j$ (1 = word present, 0 = absent, for Bernoulli)"), (r"$p_{jy}$", r"chance feature $j$ is present in class $y$"),
     (r"$\mu_y,\ \sigma_y$", r"mean and standard deviation of feature $j$ in class $y$"), (r"$\exp(\cdot)$", r"$e$ to the power of $(\cdot)$"),
     (r"$\pi$", r"the circle number $\approx 3.1416$")])),
],
"ch08": [
  ("\\thead{Kernel} & \\thead{Formula} & \\thead{Boundary shape}", L([(r"$\mathbf{a},\mathbf{b}$", r"two points"), (r"$\gamma$", r"how quickly similarity fades (``gamma'')"),
     (r"$r$", r"a constant added before the power"), (r"$d$", r"degree of the polynomial"),
     (r"$\lVert\mathbf{a}-\mathbf{b}\rVert^2$", r"squared distance between the points")])),
],
"ch12": [
  ("\\thead{Task} & \\thead{Output layer} & \\thead{Loss}", L([(r"$\hat y,\ y$", r"prediction and true value"), (r"$\hat p$", r"predicted probability of class 1"),
     (r"$\hat p_{\text{true class}}$", r"predicted probability of the correct class"), (r"$n$", r"number of examples")])),
],
"ch16": [
  ("\\thead{Loss} & \\thead{Pseudo-residual $r_i$}", L([(r"$y$", r"true value or label"), (r"$F$", r"current prediction (log-odds for classification)"),
     (r"$p=\sigma(F)$", r"predicted probability"), (r"sign", r"$+1$ if positive, $-1$ if negative")])),
],
"ch17": [
  ("\\thead{Loss} & \\thead{Gradient $g_i$} & \\thead{Hessian $h_i$}", L([(r"$y$", r"true value or label"), (r"$\hat y$", r"current prediction"),
     (r"$p=\sigma(\hat y)$", r"predicted probability")])),
],
}

import glob, os
for f in sorted(glob.glob("chapters/ch*.tex")):
    key = os.path.basename(f)[:-4]
    s = open(f).read()
    # key formulas
    if key in KF:
        parts = re.split(r"(\\end\{keyformula\})", s)
        n = 0; out = []
        for p in parts:
            if p == "\\end{keyformula}":
                if not out[-1].rstrip().endswith("\\end{wherelist}"):
                    out[-1] = out[-1].rstrip("\n") + "\n" + KF[key][n]
                n += 1
            out.append(p)
        assert n == len(KF[key]), (f, n, len(KF[key]))
        s = "".join(out)
    for anchor, leg in DISP.get(key, []):
        i = s.index(anchor); j = s.index("\\]", i) + 2
        if not s[j:j + 40].lstrip().startswith("\\begin{wherelist}"):
            s = s[:j] + "\n" + leg + s[j:]
    for anchor, leg in TABLES.get(key, []):
        i = s.index(anchor); j = s.index("\\end{center}", i) + len("\\end{center}")
        if not s[j:j + 40].lstrip().startswith("\\begin{wherelist}"):
            s = s[:j] + "\n" + leg + s[j:]
    open(f, "w").write(s)
print("legends inserted")
