# BME Data Science: Final Exam Review
Helpful shortform content: https://www.instagram.com/datasciencebrain/?hl=en

## Contents

- [1. Data: What information do we have?](#1-data-what-information-do-we-have)
- [2. Models: What do we learn from the data?](#2-models-what-do-we-learn-from-the-data)
- [3. Evaluation: Can we trust and improve the results?](#3-evaluation-can-we-trust-and-improve-the-results)
- [Slide map](#4-slide-map)

## The course in one picture

```mermaid
flowchart LR
    D["DATA<br/>Meaning, representation, quality"] --> M["MODELS<br/>Task, assumptions, learning"]
    M --> E["EVALUATION<br/>Generalization, uncertainty, usefulness"]
    E -->|"Collect or clean better data"| D
    E -->|"Tune or change the model"| M
    D -->|"Choose realistic splits"| E
```

- **Data:** What does each observation represent? What information survives preprocessing?
- **Model:** What output do we need? What relationships can the model express?
- **Evaluation:** What counts as success? Will the result hold for new cases?
- **Always connect the three.** A good model cannot repair an invalid evaluation design.

## 1. Data: What information do we have?

### 1.1 Variable type versus data modality

- **Slides:** L01; L22; L25; L28; L31.
- **Variable type:** The meaning of a value. Examples: binary, ordinal, continuous.
- **Modality:** The structure holding those values. Examples: tables, text, graphs, images.
- **Representation:** How information is encoded. Examples: SMILES, FASTA, adjacency lists.
- **Feature / descriptor:** A numerical input derived from that representation.
- **Target / label:** The outcome a supervised model learns to predict.
- **One entity can have many modalities.** A patient has measurements, notes, scans, and visit histories.
- **Input type does not determine the task.** Images can support classification or regression.

| Variable type | Information contained | Typical processing | Watch out for |
|---|---|---|---|
| Binary | Two states; presence or absence | Encode as 0/1 | Missing is not automatically 0; define the positive class |
| Categorical | Unordered membership; blood type or drug class | One-hot encoding; suitable categorical likelihoods | Integer codes can invent an order or distance |
| Ordinal | Ordered levels; cancer stage or pain category | Preserve order; choose encoding deliberately | Adjacent levels need not be equally spaced |
| Continuous | Measured magnitude; dose, glucose, temperature | Harmonize units; scale or transform when useful | Outliers, skew, detection limits, measurement error |
| Count | Number of events; mutations or word occurrences | Preserve counts; use frequencies when appropriate | Counts contain meaningful differences; they are not merely ranks |


### 1.2 Numerical and tabular data

- **Contains:** Magnitudes, differences, correlations, and interactions among measurements.
- **Examples:** Vital signs, gene expression, molecular descriptors, clinical laboratory measurements.
- **Rows:** Usually observations. **Columns:** Usually features.
- **Define the observation unit.** One row might mean a patient, visit, cell, or recording window.
- **Track repeated observations.** Ten visits from one patient are not ten independent patients.

#### Bring datasets together

- **Integration:** Combine data from multiple sources.
- **Linkage:** Identify records belonging to the same entity.
- **Aggregation:** Summarize detailed data into higher-level features.
- **Harmonization:** Align units, definitions, coding systems, and sampling intervals.
- **Deduplication:** Identify repeated records before splitting the data.
- **Tradeoff:** Aggregation reduces data volume but may hide important variation.

#### Transform a numerical feature

| Transformation | Formula | Purpose | Main limitation |
|---|---|---|---|
| Min–max scaling | $x'=(x-x_{\min})/(x_{\max}-x_{\min})$ | Put training values on a common range | Extreme values stretch the range |
| Standardization | $z=(x-\mu)/s$ | Center and scale features | Does not remove skew or create normality |
| Log transformation | $x'=\log(x)$ | Compress large positive values; reduce some right skew | Ordinary log requires positive values |

- Learn minima, maxima, means, and standard deviations from the **training portion only**.
- Apply those same fitted values to validation and test observations.
- Refit preprocessing inside every cross-validation training fold.
- A test value can fall outside `[0,1]` after training-based min–max scaling.
- Handle constant columns before dividing by a zero range or standard deviation.
- Do not add an arbitrary constant before logging without considering its meaning.
- Scaling matters for kNN, SVMs, PCA, regularized regression, and neural-network optimization.
- Ordinary threshold-based trees usually do not require feature scaling.

#### Correlation and interactions

- **Pearson correlation:** Strength and direction of a linear association.
- **Range:** $-1\le r\le1$.
- **Zero correlation:** Does not rule out a nonlinear relationship.
- **Correlation is not causation.** Confounding can create predictive associations.
- **Interaction:** The effect of one feature depends on another feature.
- Example: A biomarker may predict risk differently in younger and older patients.

$$
r=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}
{\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}}
$$

### 1.3 Text and molecular sequences

- **Slides:** L06; L25.
- **Contains:** Symbols, local patterns, order, and potentially long-range dependencies.
- **Clinical text:** Diagnoses, treatments, symptoms, chronology, and negation.
- **FASTA:** A sequence header plus nucleotide or amino-acid sequence.
- **SMILES:** A molecular graph encoded as text.
- SMILES records atoms, bonds, branches, and ring closures.
- Different valid SMILES strings can represent the same molecule.

#### Turn text into features

| Representation | What it retains | What it loses or complicates |
|---|---|---|
| Bag of words | Which words occur; their counts | Word order, grammar, and much context |
| Word n-grams | Short ordered phrases | Dependencies beyond the chosen window |
| TF-IDF | Frequent terms within a document; rarity across documents | Full semantics and long-range order |
| k-mer counts | Frequencies of local biological subsequences | Absolute positions and long-range relationships |
| Molecular fingerprints | Selected structural patterns or substructures | Some structural detail; depends on fingerprint design |
| Learned embeddings | Patterns useful to the training objective | Meaning can be opaque; transfer can fail |

- Fit the vocabulary and IDF weights on training documents.
- Use a fixed vocabulary when transforming validation and test documents.
- Normalize spelling, case, and punctuation when appropriate.
- Preserve meaningful negation. “No fever” and “fever” imply different states.
- Stop-word removal can delete clinically important information.
- A rare term can be useful, noise, or an identifier that causes leakage.
- Use graph-aware matching for molecular structures with branches and rings.
- A protein sequence is informative, but folding and function also depend on context.

**One TF-IDF convention:**

$$
\mathrm{TFIDF}(t,d)=
\frac{\mathrm{count}(t,d)}{\sum_u\mathrm{count}(u,d)}
\log\frac{N}{\mathrm{df}(t)}
$$

- $N$: Number of training documents.
- $\mathrm{df}(t)$: Number containing term $t$.
- Smoothing and logarithmic variants also exist.
- A length-$L$ sequence has $L-k+1$ overlapping k-mers when $L\ge k$.
- Example: `ACGTACGT`, $k=2$ → `AC, CG, GT, TA, AC, CG, GT`.
- Relative frequency of `AC`: $2/7$.

### 1.4 Time series and other ordered sequences

- **Slides:** L25; L26.
- **Contains:** Order, timing, trends, duration, periodicity, and temporal dependence.
- **Examples:** ECG, EEG, glucose trajectories, wearable signals, visits, and medical videos.
- **Regular sampling:** Measurements occur at fixed intervals.
- **Irregular sampling:** Time gaps vary and may themselves contain information.
- Keep timestamps, units, channel definitions, and missingness indicators.
- Align channels and sampling rates before combining measurements.
- Extract windows, peaks, intervals, slopes, or other meaningful signal features.
- Use RNNs, LSTMs, temporal CNNs, or attention when order matters.
- Avoid future measurements when predicting an earlier outcome.
- Keep overlapping windows from leaking across training and test sets.
- Match the split to the task: future periods, new patients, or both.

```text
Sequence A:  80 → 100 → 140 → 180    Rising
Sequence B: 180 → 140 → 100 →  80    Falling

Same values. Same mean: 125. Different temporal information.
```

### 1.5 Graph data

- **Slides:** L22.
- **Contains:** Entities and relationships between them.
- **Nodes / vertices:** Patients, genes, proteins, atoms, or diseases.
- **Edges:** Interactions, bonds, associations, or other defined relationships.
- **Graph:** $G=(V,E)$.
- **Order:** Number of vertices, $|V|$. **Size:** Number of edges, $|E|$.
- A graph is a relationship structure. A plotted chart is not necessarily graph data.
- A node's drawn location need not represent a measured value.

| Choice | Meaning | Practical implication |
|---|---|---|
| Directed edges | Relationships have direction | Incoming and outgoing neighbors can differ |
| Undirected edges | Relationships are symmetric | Adjacency matrix is symmetric |
| Weighted edges | Relationships have strength, cost, or another value | Interpret weights before computing paths |
| Node / edge attributes | Types or properties | Preserve atom types, bond types, or relation labels |
| Adjacency matrix | Entry records an edge or its weight | Dense storage costs $O(\lvert V\rvert^2)$ |
| Adjacency list | Each node stores its neighbors | Efficient for sparse graphs |

#### Extract graph information

- **Degree:** Number of incident edges in a simple undirected graph.
- **Closeness:** Inverse of average shortest-path distance to other nodes.
- For a connected graph: $C(v)=(|V|-1)/\sum_{u\ne v}d(v,u)$.
- **PageRank:** Importance reflects connections from other important nodes.
- **Dijkstra:** Repeatedly visit the unvisited node with the smallest known distance.
- Update neighbor distances through that node.
- Dijkstra requires nonnegative edge costs.
- **Jaccard link score:** Shared neighbors divided by all distinct neighbors.

$$
J(u,v)=\frac{|N(u)\cap N(v)|}{|N(u)\cup N(v)|}
$$

- High Jaccard can suggest a missing interaction.
- It uses local overlap, not the full graph structure.
- An unobserved edge is not automatically a confirmed negative interaction.
- Decide whether evaluation concerns new links, new nodes, or entirely new graphs.
- Remove held-out links from any features that would reveal those links.

### 1.6 Images and spatial data

- **Slides:** L28; L29.
- **Contains:** Intensity, color, texture, shape, boundaries, and spatial arrangement.
- **Examples:** X-rays, CT, MRI, microscopy, histology, and skin-lesion images.
- **Raster:** Pixel values stored in arrays.
- **Vector:** Shapes and coordinates stored as drawing instructions.
- **Channels:** Separate intensity arrays, such as red, green, and blue.
- **Voxel:** A volume element in a 3D image.
- Voxel spacing matters. A voxel need not be a cube.
- **Lossless compression:** Preserves original values.
- **Lossy compression:** Changes values and may remove useful detail.

#### Process images

- Harmonize image size, orientation, physical scale, and channel definitions.
- Normalize intensities appropriately for the acquisition method.
- Flattening pixels preserves values but gives a basic model no built-in spatial structure.
- Small translations or rotations can greatly change a flattened vector.
- Color histograms retain color frequencies but discard spatial arrangement.
- Bag of visual words counts learned patch categories.
- Fit the visual vocabulary using training data only.
- Edge detectors emphasize rapid intensity changes.
- CNNs learn spatial filters from the task instead of fixing every filter manually.
- Inspect scanner effects, borders, text labels, rulers, and skin markings.
- Split by patient before extracting image patches or making augmented copies.

#### Recognize common image filters

```text
Prewitt x             Prewitt y            Box blur
 1  0 -1               1  1  1             1  1  1
 1  0 -1               0  0  0       (1/9) 1  1  1
 1  0 -1              -1 -1 -1             1  1  1

Laplacian             Sharpen
 0  1  0               0 -1  0
 1 -4  1              -1  5 -1
 0  1  0               0 -1  0
```

- **Prewitt:** Approximate directional intensity gradients.
- **Box blur:** Average a neighborhood; suppress high-frequency detail.
- **Laplacian:** Approximate a second spatial derivative; emphasize rapid changes.
- **Sharpen:** Preserve the image while emphasizing local contrast.
- Kernel sign conventions can reverse edge-response signs.
- A detail map can be formed as `original − blurred`.
- Sharpening can add a scaled detail map back to the original.
- An image-filter kernel and an SVM similarity kernel are different concepts.

### 1.7 Paired and multimodal data

- **Slides:** L31; L32.
- **Contains:** A relationship between two observations or modalities.
- **Homogeneous pairs:** Two ECGs, two drugs, or two patient measurements.
- **Heterogeneous pairs:** Image–report or drug–protein pairs.
- **Pre–post data:** Compare the same subject before and after an intervention.
- **Matched trial:** Compare similar participants assigned to different treatments.
- **Crossover trial:** Each participant receives both treatments in different periods.
- Crossover analysis must consider treatment order, period, and carryover.
- **ML pair labels:** May indicate similarity, matching, or interaction.
- A positive similarity pair depends on the task's definition of “similar.”
- Shared-weight Siamese encoders fit same-type comparisons naturally.
- Different modalities may need different encoders into a comparable representation.
- Split entities before forming pairs. Reused entities can cause leakage.
- Thousands of pairs do not imply thousands of independent observations.

### 1.8 Choose a meaningful similarity measure

- **Slides:** L06; L07; L09; L22.

| Measure | Definition or idea | Suitable information | Main caution |
|---|---|---|---|
| Euclidean distance | $\sqrt{\sum_j(x_j-z_j)^2}$ | Straight-line distance in numerical space | Scale and extreme values matter |
| Manhattan distance | $\sum_j\lvert x_j-z_j\rvert$ | Additive coordinate differences | Scaling still matters |
| Cosine similarity | $x^Tz/(\lVert x\rVert\lVert z\rVert)$ | Direction or composition of nonzero vectors | Magnitude is ignored |
| Hamming distance | Number of differing positions | Equal-length aligned strings or binary vectors | Cannot directly handle insertions |
| Levenshtein distance | Minimum edits | Strings with insertions, deletions, substitutions | Standard edits have equal cost |
| KL divergence | $\sum_iP_i\log(P_i/Q_i)$ | Probability distributions | Asymmetric; can be infinite |
| Jaccard similarity | Intersection size / union size | Sets and graph neighborhoods | Shared absences do not count |

- A metric satisfies nonnegativity, identity, symmetry, and the triangle inequality.
- KL divergence is not a metric.
- `1 − cosine similarity` is not generally a metric either.
- KL needs matching outcomes and normalized probabilities.
- If $P_i>0$ and $Q_i=0$, that KL contribution is infinite.
- A useful representation and distance should preserve differences relevant to the task.

### 1.9 Missingness, outliers, and sparse data

- **Slides:** L18; L19.
- **Sparse data:** Many entries are zero. Those zeros may be meaningful observations.
- **Missing data:** Values are unknown or unavailable.
- Do not confuse an observed zero with an unmeasured value.

| Mechanism | Meaning | Example | Consequence |
|---|---|---|---|
| MCAR | Missingness is unrelated to observed or missing values | Random equipment failure unrelated to the sample | Complete cases may remain representative; precision falls |
| MAR | Given observed information, missingness does not depend on the missing value | Missingness depends on a recorded device or patient attribute | Include relevant observed information in the missing-data strategy |
| MNAR | Missingness still depends on unobserved values or factors | Measurements below a detection limit disappear | Requires assumptions about the missingness process |

- The same story can imply different mechanisms depending on what was recorded.
- **Complete-case deletion:** Simple, but loses observations and may introduce selection bias.
- **Mean / median imputation:** Fast, but reduces variability and distorts relationships.
- **Neighbor imputation:** Uses similar records; depends on meaningful distances.
- **Model-based imputation:** Predicts a missing feature from observed features.
- **Multiple imputation:** Creates several plausible datasets to represent imputation uncertainty.
- Fit imputers on training data. Never use unavailable future labels as predictors.
- A missingness indicator may be informative, but can encode healthcare-access differences.
- Even MCAR does not make arbitrary imputation unbiased.

#### Outliers

- Possible causes: measurement errors, data-entry errors, rare events, or real biological variation.
- Inspect the cause before deleting an unusual observation.
- Z-scores can flag extremes when the distributional assumptions are reasonable.
- Isolation forests isolate unusual observations with relatively short random tree paths.
- An anomaly score identifies unusualness, not necessarily an error.
- Check whether exclusions disproportionately remove a patient subgroup.

### 1.10 High-dimensional data and feature reduction

- **Slides:** L09; L12.
- Many features require more observations to cover the input space.
- Irrelevant features can dominate distance calculations.
- Nearest and farthest distances may become less distinguishable.
- Chance patterns become easier to find.
- **Hughes phenomenon:** More features can eventually hurt performance when sample size is fixed.
- **Texas sharpshooter fallacy:** Find a pattern first, then treat it as a prespecified discovery.
- High-dimensional geometry depends on the distribution; “points lie on a hypersphere” is an intuition, not a universal rule.

| Approach | What it does | Benefit | Limitation |
|---|---|---|---|
| Low-variance filtering | Removes nearly constant features | Simple and label-free | Rare-event indicators may be valuable |
| Correlation filtering | Removes redundant predictors | Reduces duplication and instability | Pairwise filtering can miss complex redundancy |
| Target correlation / mutual information | Scores association with the target | Fast supervised filtering | Single-feature scores can miss interactions |
| Wrapper selection | Trains models on candidate subsets | Tailored to a model and task | Expensive; can overfit validation data |
| Embedded selection | Selects during fitting | Examples: LASSO and tree splits | Selection depends on the model |
| PCA | Creates orthogonal directions of high variance | Compresses correlated numerical data | High variance need not predict the target |
| LDA | Finds directions separating known classes | Uses target information | Requires labels; fit within training folds |

- **Selection:** Keep a subset of original features.
- **Extraction:** Create new features. PCA is extraction, not literal feature selection.
- Mutual information captures linear or nonlinear dependence: $I(X;Y)=H(Y)-H(Y\mid X)$.
- PCA steps: center → covariance matrix → eigendecomposition → rank eigenvalues → project.
- Standardize before PCA when differences in units would otherwise dominate.
- PCA loadings describe directions. Scores describe observation coordinates.
- Use explained variance and a scree plot to understand compression.
- Use validation performance to choose components for prediction.
- Centered data have at most $\min(n-1,p)$ nonzero-variance principal components.

### 1.11 Imbalanced data and sampling

- **Slides:** L05; L15.
- Biomedical positives can be rare: disease cases, active compounds, or rare cell types.
- A majority-class predictor can achieve high accuracy while missing every positive.
- Resampling changes what the model sees during training.
- Apply sampling **inside training folds only**.
- Preserve realistic prevalence in validation and final testing, unless the study specifies otherwise.

| Method | What changes | Main tradeoff |
|---|---|---|
| Random undersampling | Delete some majority observations | Faster; may discard useful information |
| Random oversampling | Repeat minority observations | Changes weighting; adds no new independent information |
| Tomek links | Remove selected opposite-class mutual nearest neighbors | Cleans overlap; can remove useful boundary cases |
| Edited nearest neighbors | Remove cases disagreeing with nearby labels | Smooths boundaries; may erase meaningful exceptions |
| Condensed nearest neighbors | Retain cases needed to correct nearest-neighbor errors | Smaller reference set; may retain noisy cases |
| SMOTE | Interpolate between minority neighbors | Adds synthetic examples; may create implausible combinations |
| Active subsampling | Keep observations judged informative | Model-dependent; may introduce selection bias |

- Class or sample weights are another way to change the training objective.
- Interpolating ordinary numerical vectors is not automatically meaningful for categories or molecules.
- Rebalancing can change probability calibration. Recheck it on representative data.
- **Acronym trap:** Condensed nearest neighbors and convolutional neural networks both use “CNN.”

## 2. Models: What do we learn from the data?

### 2.1 Start with the task

| Task | Desired output | Example |
|---|---|---|
| Regression | A numerical value | Predict a measured drug response |
| Classification | A class or class probabilities | Predict disease versus no disease |
| Clustering | Groups without predefined class labels | Discover patient subgroups |
| Dimensionality reduction | A compact representation | Summarize gene-expression profiles |
| Anomaly detection | Unusualness or an anomaly flag | Detect atypical sensor recordings |
| Generation / reconstruction | A new or reconstructed sample | Generate a peptide; denoise an ECG |
| Similarity / metric learning | An embedding or pairwise score | Match ECGs with the same rhythm |
| Reinforcement learning | A policy for sequential actions | Choose actions using cumulative reward |

- Supervised learning uses known targets.
- Unsupervised learning discovers structure without ordinary outcome labels.
- Self-supervised targets come from the data itself, such as reconstruction or next-token prediction.
- Semi-supervised learning combines labeled and unlabeled information.
- These categories can overlap within one workflow.

### 2.2 Model comparison at a glance

| Model | Main task in this course | How it fits relationships | What can we learn from it? |
|---|---|---|---|
| Linear regression | Regression | Linear in coefficients; additive in supplied features | Conditional associations from coefficients |
| Polynomial / nonlinear regression | Regression | Chosen curved functions or transformed features | Shape and parameters of the fitted response |
| Logistic regression | Classification | Linear log odds; sigmoid probabilities | Log-odds coefficients and odds ratios |
| Ridge / LASSO | Regularized prediction | Penalize coefficient size | Shrinkage; LASSO can select features |
| kNN | Classification or regression | Local votes or averages; flexible boundaries | Similar reference observations |
| Linear SVM | Classification | Maximum-margin hyperplane | Support vectors; scaled coefficients |
| Kernel SVM | Classification | Linear separation in an implicit feature space | Support vectors; usually needs post-hoc explanations |
| Decision tree | Classification or regression | Recursive splits; piecewise-constant predictions | Rules, interactions, split-based importance |
| Random forest | Classification or regression | Ensemble of randomized trees | Importance, proximity, disagreement |
| Boosted ensemble | Classification or regression | Sequentially correct earlier errors | Ensemble importance; depends on base learners |
| Naive Bayes | Classification | Class priors and feature likelihoods | Which observed features favor each class |
| k-means | Clustering | Nearest centroids; squared-distance objective | Cluster centers and assignments |
| Hierarchical clustering | Clustering | Merge or split groups using linkage rules | Nested groups in a dendrogram |
| Neural network | Depends on output and loss | Learned compositions of transformations | Learned representations; post-hoc explanations |
| RNN / LSTM | Sequence prediction or generation | Recurrence and memory | Temporal representations |
| Convolutional neural network | Image or sequence tasks | Shared local filters; hierarchical features | Feature maps; local patterns |
| Autoencoder / VAE | Representation, reconstruction, generation | Encoder–decoder mapping | Latent structure; reconstruction behavior |
| Siamese network | Similarity and few-shot tasks | Shared encoders and pairwise objectives | A task-specific distance space |
| Transformer | Classification, regression, or generation | Attention plus nonlinear feed-forward layers | Contextual representations |
| GAN | Generation | Generator and discriminator compete | A learned sample distribution |

- “Linear” can describe coefficients, a feature-space boundary, or an input–output relationship.
- Specify which meaning you intend.
- A model architecture alone does not determine its task.
- The target, output layer, and loss complete the specification.

### 2.3 Linear and nonlinear regression

- **Slides:** L02; L04.
- Simple linear regression: $\hat y=mx+b$.
- Multiple regression: $\hat y=\beta_0+\sum_j\beta_jx_j$.
- Ordinary least squares minimizes $\sum_i(y_i-\hat y_i)^2$.
- Simple-regression estimates:

$$
m=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},
\qquad b=\bar y-m\bar x.
$$

- $\beta_j$ describes the fitted change in outcome per unit of $x_j$.
- Hold the other included predictors fixed when interpreting that coefficient.
- Compare coefficient magnitudes only after considering units and correlations.
- Extrapolation beyond the observed feature range can be unreliable.
- A coefficient is an association, not proof of a biological mechanism.

#### Assumptions and diagnostics

- The conditional mean should be well described by the chosen function.
- Errors should have mean zero conditional on the included predictors.
- Independence matters; repeated measurements can violate it.
- Homoscedasticity means constant error variance.
- Error normality supports conventional small-sample inference.
- Normally distributed predictors are **not** a requirement for fitting OLS.
- Strong predictor collinearity can make individual coefficients unstable.
- Use residual plots and Q–Q plots; do not rely only on $R^2$.

#### Fit curves deliberately

- Biomedical examples: saturating dose responses and exponential decay.
- Polynomial features can create a curved function of the original input.
- $\beta_0+\beta_1x+\beta_2x^2$ is still linear in its coefficients.
- Genuinely nonlinear parameterizations may require iterative optimization.
- More flexibility increases the ability to fit signal and noise.

#### Regularization

$$
\text{Ridge: }\min_\beta\left[\mathrm{RSS}+\lambda\sum_j\beta_j^2\right]
\qquad
\text{LASSO: }\min_\beta\left[\mathrm{RSS}+\lambda\sum_j|\beta_j|\right]
$$

- The intercept is usually excluded from the penalty.
- **Ridge / L2:** Shrinks coefficients; usually retains all features.
- **LASSO / L1:** Can set coefficients exactly to zero.
- Larger $\lambda$ generally gives stronger shrinkage and a simpler fit.
- Excessive shrinkage can underfit.
- Standardization makes penalties more comparable across numerical features.
- Correlated features can share importance or be selected unstably.
- Select $\lambda$ using validation data, not the final test set.
- L1 and L2 penalties can also regularize logistic regression.

### 2.4 Logistic regression

- **Slides:** L04; L14.
- The task is classification despite the name “regression.”
- A linear score is transformed into a probability.

$$
z=\beta_0+\beta^Tx,
\qquad p=P(y=1\mid x)=\frac{1}{1+e^{-z}},
\qquad \log\frac{p}{1-p}=z.
$$

- Fit coefficients by maximum likelihood, or equivalently minimize negative log-likelihood.
- For binary outcomes, the usual loss is binary cross-entropy.
- Predict positive when $p\ge t$, for a chosen threshold $t$.
- At $t=0.5$, the boundary satisfies $z=0$.
- Probability changes nonlinearly, while log odds change linearly in supplied features.
- $\beta_j$: Change in log odds for a one-unit increase in $x_j$.
- $e^{\beta_j}$: Multiplicative change in odds, holding other predictors fixed.
- A probability output is not automatically well calibrated.
- Multiclass probabilities can be produced with softmax.

### 2.5 Nearest neighbors

- **Slides:** L06; L07.
- Core assumption: Relevant nearby observations tend to have similar outcomes.
- This is a similarity assumption, not a demonstration of causality.
- **1-NN:** Copy the nearest training observation's target.
- **kNN classification:** Use a majority or weighted vote.
- **kNN regression:** Average or distance-weight neighbor outcomes.
- A simple class-probability estimate is the positive fraction among neighbors.
- Neighbor agreement is an uncertainty clue, not a calibration guarantee.
- **Small $k$:** Flexible; sensitive to noise and isolated cases.
- **Large $k$:** Smoother; may erase local structure or favor the majority class.
- Tune $k$, distance, weighting, and feature processing together.
- It is a lazy learner: little fitting, potentially expensive prediction.
- Storage and neighbor search become costly for large datasets.
- High-dimensional or irrelevant features can make neighbors meaningless.
- Standard kNN regression predicts within the range of its neighbors' outcomes.
- Neighbors provide example-based explanations, not a global coefficient ranking.

### 2.6 Support vector machines and kernels

- **Slides:** L09; L10.
- A hyperplane satisfies $w^Tx+b=0$.
- SVMs favor a large margin between the boundary and the nearest constraining observations.
- Those observations are the **support vectors**.
- In a soft-margin model, points inside or violating the margin can also be support vectors.
- Hard-margin separation assumes the training classes can be perfectly separated.
- Soft-margin SVMs allow margin violations through slack variables.

**A common soft-margin convention:**

$$
\min_{w,b,\xi}\frac12\|w\|^2+C\sum_i\xi_i,
\quad y_i(w^Tx_i+b)\ge1-\xi_i,
\quad \xi_i\ge0,
\quad y_i\in\{-1,+1\}.
$$

- Large $C$: Penalize violations more strongly; can fit training irregularities.
- Small $C$: Tolerate more violations; favor stronger regularization.
- The slides use $\lambda$ for an error-cost coefficient in this objective.
- Interpret a hyperparameter from its equation. Symbols are not universal.

#### The kernel trick

$$
K(x,z)=\langle\phi(x),\phi(z)\rangle
$$

- Compute an inner product in a transformed space without explicitly constructing that space.
- A linear boundary there can become nonlinear in the original inputs.
- **Linear:** $K(x,z)=x^Tz$.
- **Polynomial:** $K(x,z)=(\gamma x^Tz+c)^d$.
- **RBF:** $K(x,z)=\exp(-\gamma\|x-z\|^2)$.
- Large RBF $\gamma$: More local influence; potentially more intricate boundaries.
- Hybrid kernels can combine valid similarities from different feature groups.
- Scale inputs and tune kernel settings inside validation.
- A linear SVM's coefficients can be inspected with scale-aware caution.
- Kernel SVMs generally need model-agnostic interpretation methods.
- Margin scores are not automatically probabilities.

### 2.7 Decision trees, forests, and boosting

- **Slides:** L13; L15; L16; L17.

#### Decision trees

- Split observations using feature-based questions.
- Choose the best available split greedily at each step.
- Repeat within each child node.
- At a leaf, predict a class or a numerical summary.
- Squared-error regression leaves predict their training-target mean.
- Standard CART predictions are piecewise **constant**.
- Successive splits can represent nonlinearities and interactions.
- Small trees provide readable rules.
- Deep trees can fit noise and change sharply after small data changes.
- Limit depth, require larger leaves, or prune using validation.
- Missing-value and categorical support depend on the particular tree implementation.

**Classification impurity:**

$$
H=-\sum_c p_c\log_2p_c,
\qquad G=1-\sum_c p_c^2,
\qquad E=1-\max_c p_c.
$$

**Split gain:**

$$
\mathrm{Gain}=I(P)-\frac{n_L}{n_P}I(L)-\frac{n_R}{n_P}I(R).
$$

- Weight child impurities by their sample counts.
- Pure nodes have zero classification impurity.
- Regression trees instead reduce a numerical loss, such as squared error.
- Impurity-based importance sums a feature's weighted impurity reductions.

#### Ensembles

| Method | Training pattern | Main idea | Important caution |
|---|---|---|---|
| Bagging | Independent bootstrap fits | Average unstable learners to reduce variance | Highly correlated learners give less benefit |
| Random forest | Bagging plus random feature subsets at each split | Make trees more diverse | Tune tree complexity and feature sampling |
| Boosting | Sequential fits | Focus on earlier errors or loss gradients | Noise can receive excessive attention |

- **Bootstrap:** Sample observations with replacement.
- **Random-forest regression:** Average tree predictions.
- **Random-forest classification:** Aggregate tree votes or class probabilities.
- More trees usually stabilize the ensemble, with diminishing returns and greater cost.
- `max_features` / `mtry` controls candidate features at each split.
- Too many candidate features can make trees highly correlated.
- Too few can weaken individual trees.
- Other meaningful settings include depth and minimum leaf size.
- **OOB prediction:** Use only trees that did not train on that observation.
- OOB evaluation does not automatically solve patient or time dependence.
- **Forest proximity:** Fraction of trees in which two observations share a leaf.
- Tree disagreement offers an uncertainty signal. It can still miss shared errors.

### 2.8 Naive Bayes

- **Slides:** L19.
- Predict classes using priors and class-conditional feature likelihoods.
- The “naive” assumption is feature independence **conditional on the class**.

$$
P(c\mid x)=\frac{P(x\mid c)P(c)}{P(x)},
\qquad P(c\mid x)\propto P(c)\prod_jP(x_j\mid c).
$$

- **Prior:** Class frequency before considering this observation's features.
- **Likelihood:** How compatible the observed features are with a class.
- **Posterior:** Updated class probability after considering the features.
- **Evidence:** Normalizer shared across candidate classes for the observation.
- Predict the class with the largest posterior under equal error costs.
- Match likelihoods to data: Bernoulli, categorical, multinomial, or Gaussian.
- **Lidstone smoothing:** Add $\alpha>0$ to category counts to avoid zero probabilities.
- For $K$ possible categories: $(n_k+\alpha)/(n+K\alpha)$.
- A missing feature can be marginalized out by omitting its likelihood factor.
- This requires appropriate assumptions; informative missingness needs additional care.
- Not every software implementation accepts missing values directly.
- Correlated features can double-count evidence and produce overconfident probabilities.
- The decision boundary can be linear or nonlinear, depending on the feature likelihoods.
- Inspect class-specific likelihoods or log-likelihood contributions for interpretation.

### 2.9 Unsupervised structure: embeddings and clusters

- **Slides:** L06; L09; L20; L21.

#### Dimensionality reduction

- **PCA:** Preserve large directions of variance through a linear projection.
- **MDS:** Place observations in fewer dimensions while preserving pairwise distances as well as possible.
- **SNE:** Represent neighborhoods as probabilities; minimize a KL-divergence objective.
- **t-SNE:** Uses a heavy-tailed low-dimensional distribution to address crowding.
- t-SNE emphasizes local neighborhoods.
- Do not interpret its axes as named biological variables.
- Do not assume distances between separated t-SNE clusters preserve global distances.
- A visually distinct group can reflect batch effects or parameter choices.
- Dimensionality reduction does not itself prove that real clusters exist.

#### k-means

$$
\min_{C_1,\ldots,C_K}\sum_{k=1}^K\sum_{i\in C_k}\|x_i-\mu_k\|^2
$$

- Choose $K$ and initialize centers.
- Assign each observation to its nearest center.
- Replace each center with its assigned observations' mean.
- Repeat until assignments or the objective stabilize.
- Try multiple initializations; the algorithm can reach local optima.
- Scale features when units should not dominate.
- Works best for compact, roughly spherical groups of comparable spread.
- Can struggle with elongated groups, unequal densities, and outliers.
- Cluster numbers are arbitrary identifiers, not ordered classes.

#### Hierarchical clustering

- **Agglomerative:** Start with individual observations; repeatedly merge clusters.
- **Divisive:** Start with a large group; repeatedly split it.
- The result is a dendrogram showing nested relationships.
- A cut height determines the final grouping.
- A hierarchy postpones choosing $K$; it does not eliminate that decision.

| Linkage | Distance between groups | Typical behavior |
|---|---|---|
| Single | Closest cross-cluster pair | Can form long chains |
| Complete | Farthest cross-cluster pair | Favors compact groups; sensitive to extremes |
| Average | Average cross-cluster distance | Balances individual pair distances |
| Centroid | Distance between cluster means | Can produce dendrogram inversions |
| Ward | Increase in within-cluster sum of squares | Favors compact groups; tied to Euclidean geometry |

- **Hard clustering:** One assigned cluster per observation.
- **Soft clustering:** Weighted or probabilistic membership across groups.
- Cluster centers and profiles suggest hypotheses; they do not establish diagnoses or mechanisms.

### 2.10 Neural networks and optimization

- **Slides:** L23; L24.
- A neuron forms a weighted sum, adds a bias, and applies an activation.

$$
z=w^Tx+b,\qquad h=f(z).
$$

- **Weight:** Strength of a connection.
- **Bias:** Shift of a neuron's response.
- **Activation:** Output produced for the current input.
- **Perceptron:** Linear score followed by a threshold.
- One perceptron can represent OR, but cannot separate XOR.
- Hidden layers with nonlinear activations can represent nonlinear relationships.
- Stacking only affine layers still gives an affine function.
- **ReLU:** $\max(0,z)$. **Sigmoid:** $1/(1+e^{-z})$.
- **Universal approximation:** Suitable weights can approximate continuous functions on compact domains.
- It does not guarantee that training finds those weights or generalizes.

#### Match output and loss to the task

| Task | Typical output | Typical training loss |
|---|---|---|
| Regression | Unrestricted numerical output | MSE or another regression loss |
| Binary classification | Sigmoid probability | Binary cross-entropy |
| Mutually exclusive multiclass classification | Softmax probabilities | Multiclass cross-entropy |
| Reconstruction | Output shaped like the target input | Reconstruction loss appropriate to the data |

$$
L_{\mathrm{BCE}}=-\frac1n\sum_i\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
$$

#### Training cycle

- **Forward pass:** Compute predictions.
- **Loss:** Compare predictions with targets.
- **Backpropagation:** Apply the chain rule to compute parameter gradients.
- **Optimizer step:** Update parameters using those gradients.

$$
\theta_{\mathrm{new}}=\theta_{\mathrm{old}}-\eta\nabla_\theta L.
$$

- **Learning rate $\eta$:** Controls step size.
- Too small: Slow progress. Too large: Overshooting or instability.
- **Batch gradient descent:** Use the whole training set per update.
- **Strict SGD:** Use one observation per update.
- **Mini-batch:** Use a small group per update.
- **Epoch:** One full pass through the training set.
- **Parameters:** Weights and biases learned in a fit.
- **Hyperparameters:** Architecture, learning rate, batch size, and regularization settings.
- A dense layer with $a$ inputs and $b$ outputs has $ab+b$ parameters.
- Ordinary hard-label accuracy and MCC are evaluation metrics, not standard differentiable training losses.

### 2.11 RNNs, LSTMs, and sequence generation

- **Slides:** L26.
- An RNN updates a state using the current input and previous state.
- $h_t=f(h_{t-1},x_t)$.
- Shared parameters let the network process sequences of varying length.
- Use final or per-step states for classification, regression, or sequence outputs.
- During generation, predict a next-token distribution and feed generated tokens back in.
- Repeated multiplication during backpropagation can shrink gradients.
- **Vanishing gradients:** Early inputs receive weak learning signals across long sequences.
- **LSTM:** Uses a cell state and gates to regulate retained and updated information.
- Forget, input, and output gates help manage memory.
- LSTMs mitigate long-dependency problems; they do not guarantee perfect memory.

### 2.12 Convolutional neural networks

- **Slides:** L28; L29.
- Learn small filters shared across spatial or temporal positions.
- Each filter produces a feature map.
- Early layers can detect simple patterns; later layers combine them.
- Local connectivity and shared weights reduce parameter requirements relative to dense image layers.
- **Kernel size:** Size of the local region inspected.
- **Filter count:** Number of learned pattern detectors.
- **Stride:** Distance moved between filter applications.
- **Padding:** Boundary handling that affects output size.
- **Pooling:** Summarize a neighborhood using a maximum or average.
- Larger strides or pooling often reduce feature-map size.
- Pooling can reduce sensitivity to small shifts, but also loses spatial detail.
- Stacking layers expands the effective receptive field.
- Train all filter weights through backpropagation.
- CNNs can process images, 1D signals, and sequences; graph convolution requires graph-aware operations.
- Weight sharing does not automatically give full rotation or scale invariance.

**One output dimension, without dilation:**

$$
n_{\mathrm{out}}=\left\lfloor\frac{n_{\mathrm{in}}+2p-k}{s}\right\rfloor+1.
$$

- $p$: Padding. $k$: Kernel size. $s$: Stride.
- A convolution layer has $(k_hk_w c_{\mathrm{in}}+1)c_{\mathrm{out}}$ parameters when each filter has a bias.
- These formulas extend the slide examples for calculation practice.

### 2.13 Autoencoders, VAEs, and GANs

- **Slides:** L26; L32.

```mermaid
flowchart LR
    X["Input x"] --> E["Encoder"] --> Z["Latent representation z"] --> D["Decoder"] --> R["Reconstruction x-hat"]
    X -. "Compare input and reconstruction" .-> R
```

- **Autoencoder:** Learn an encoder and decoder using reconstruction error.
- **Undercomplete:** A smaller latent representation creates a bottleneck.
- **Overcomplete:** Additional constraints can prevent trivial copying.
- **Denoising:** Train with corrupted inputs and clean targets.
- Low reconstruction loss does not guarantee useful predictive features.
- An ordinary autoencoder does not define a reliable prior for generating new samples.

#### Variational autoencoder

- Encode each input as a latent distribution, often through $\mu$ and $\sigma$.
- Sample with $z=\mu+\sigma\odot\epsilon$, where $\epsilon\sim N(0,I)$.
- Train with a reconstruction term plus a KL penalty toward a chosen prior.
- For generation, sample from the prior and decode.
- The KL term encourages a latent space that supports sampling.
- A VAE is more than an ordinary autoencoder with arbitrary added noise.

#### Generative adversarial network

- **Generator:** Produce samples from noise or a conditioning input.
- **Discriminator:** Distinguish generated samples from real samples.
- Train them with opposing objectives.
- The discriminator supplies a learned training signal.
- **Mode collapse:** Many inputs produce the same or a narrow set of outputs.
- Fooling the discriminator does not prove biological validity or usefulness.

### 2.14 Siamese networks and one-shot learning

- **Slides:** L31.
- Apply the same encoder to two same-type inputs.
- Compare the resulting embeddings.
- Pull positive pairs closer together.
- Penalize negative pairs that are too close.
- In a margin loss, distant negative pairs may already have zero penalty.
- The definition of positive pairs determines what the embedding learns.

```mermaid
flowchart LR
    A["ECG A"] --> E1["Encoder: shared weights"] --> Z1["Embedding A"]
    B["ECG B"] --> E2["Encoder: shared weights"] --> Z2["Embedding B"]
    Z1 --> D["Distance and pair loss"]
    Z2 --> D
```

- **One-shot:** One labeled reference per new class at prediction time.
- Usually relies on substantial earlier training on other data or classes.
- Embed the query and references; select the nearest relevant reference.
- **Shot:** References per class. **k in kNN:** Number of neighbors used to predict.
- Test genuinely novel-class performance by holding out classes during encoder training.
- Poor references or unrelated new domains can defeat the approach.

### 2.15 Attention and transformers

- **Slides:** L32.
- Attention combines information using learned, input-dependent weights.
- **Query:** What information this position seeks.
- **Key:** How another position can be matched to the query.
- **Value:** The information contributed after matching.
- Learned projections create $Q=XW_Q$, $K=XW_K$, and $V=XW_V$ in self-attention.

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.
$$

- Compare queries with keys → normalize scores → form weighted sums of values.
- **Self-attention:** Queries, keys, and values come from the same sequence.
- **Cross-attention:** Queries attend to representations from another sequence or modality.
- **Multi-head attention:** Learn several sets of relationships in parallel.
- **Positional information:** Supplies order that attention alone does not encode.
- **Causal mask:** Blocks access to future tokens during autoregressive prediction.
- **Feed-forward layers:** Apply nonlinear transformations at each position.
- **Residual / skip connections:** Add a block's input to its transformed output.
- A transformer combines these components across stacked layers.
- Attention weights are not automatically faithful causal explanations.
- CNNs, RNNs, autoencoders, and attention can be combined within one system.

### 2.16 What can a model tell us? Feature importance and XAI

- **Slides:** L14; L30.
- **Global explanation:** Behavior across observations.
- **Local explanation:** Why one observation received its prediction.
- **Intrinsic interpretation:** Read the model itself, such as a small tree.
- **Post-hoc explanation:** Analyze a fitted model afterward.
- **Model-agnostic:** Works through model inputs and outputs.
- A post-hoc method can still require a particular model architecture.

| Question | Method | What to check |
|---|---|---|
| How is a predictor associated with output? | Regression coefficients | Units, collinearity, interactions |
| Which features improved tree splits? | Impurity-based importance | Bias toward many candidate split points |
| Which features support this model's score? | Permutation importance | Evaluation metric and feature dependence |
| Could we do well without a feature? | Remove it and retrain | Retraining can reveal substitutes |
| How does average predicted output vary? | Partial dependence plot, PDP | Unrealistic combinations of correlated inputs |
| How does the response vary by individual? | Individual conditional expectation, ICE | Heterogeneous curves and interactions |
| Why this prediction relative to a baseline? | SHAP | Reference population and output scale |
| What simple model approximates nearby behavior? | LIME | Perturbation design and local fidelity |
| What rule tends to preserve the prediction? | Anchor | Rule coverage and precision |
| What change would flip the model output? | Counterfactual | Plausibility and actionability |
| Can simple rules summarize a black box? | Surrogate tree | Fidelity to the original model |

- **Permutation:** Keep the model fixed, shuffle one feature, then measure the score change.
- This is distinct from retraining after perturbation or feature removal.
- Correlated alternatives can make an important feature appear dispensable. [Permutation importance reference](https://scikit-learn.org/stable/modules/permutation_importance.html)
- **SHAP:** $f(x)=\phi_0+\sum_j\phi_j$ on the explained output scale.
- Positive and negative contributions move output above or below a reference baseline.
- A common global summary is mean absolute SHAP value.
- SHAP may explain log odds rather than probability; read the plot's units.
- **Surrogate fidelity:** Agreement with the original model.
- **Predictive accuracy:** Agreement with actual outcomes.
- A faithful explanation of an inaccurate model remains an explanation of an inaccurate model.
- Self-explainable architectures build explanations into their outputs or structure.
- Explanation quality still requires checking.
- **Feature importance and counterfactual predictions do not establish causality.**

### 2.17 Advanced learning strategies

- **Slides:** L35.

| Strategy | Central idea | Biomedical example | Main risk |
|---|---|---|---|
| Multi-task learning | Learn related targets jointly | Predict activity and toxicity together | Conflicting tasks can hurt one another |
| Transfer learning | Reuse learning from a source task or domain | Fine-tune a pretrained image model | Negative transfer from a mismatched source |
| Reinforcement learning | Learn actions to maximize cumulative reward | A simulated treatment-control task | Reward design and evaluation may miss harmful behavior |
| Active learning | Choose which unlabeled observations to label next | Request labels for uncertain tissue regions | Unrepresentative or noisy queries |

- Transfer can reuse **instances**, **features**, **parameters**, or **relations**.
- Multi-task learning shares information during joint learning.
- Transfer learning reuses information acquired elsewhere or earlier.
- Active-learning loop: train → select examples → acquire labels → retrain.
- **Exploration:** Seek uncertain or poorly covered regions.
- **Exploitation:** Seek examples expected to satisfy the desired objective.
- Balanced selection can combine uncertainty, diversity, and predicted utility.
- Reinforcement learning involves an agent, environment, state, action, policy, and reward.
- A policy chooses actions. A predictive model estimates outcomes.
- These strategies can be combined; they are not mutually exclusive model families.

## 3. Evaluation: Can we trust and improve the results?

### 3.1 Prepare the modeling question first

- **Slides:** L03; L08; L24.
- Define the target, prediction time, and intended population.
- Identify what information will actually be available at prediction time.
- Choose the observation unit and independent grouping unit.
- Specify the consequences of different errors.
- Choose a primary metric before comparing many alternatives.
- Establish a baseline: mean prediction, majority class, simple regression, or kNN.
- Check label quality, duplicates, missingness, imbalance, and acquisition differences.
- Design splits around the intended generalization claim.

### 3.2 Separate fitting, selection, and final assessment

```mermaid
flowchart TD
    A["Available data"] --> S["Split by the deployment question"]
    S --> DEV["Development data"]
    S --> TEST["Held-out final test data"]
    DEV --> CV["Training and validation folds"]
    CV --> FIT["Fit preprocessing and model<br/>on each training fold"]
    FIT --> VAL["Score validation folds<br/>choose settings"]
    VAL --> FINAL["Fit chosen procedure on development data<br/>preserve separate calibration if needed"]
    FINAL --> FREEZE["Freeze features, model, and threshold"]
    TEST --> EVAL["Final assessment"]
    FREEZE --> EVAL
```

- **Training:** Fit model parameters and learned preprocessing.
- **Validation:** Choose features, models, hyperparameters, thresholds, and stopping rules.
- **Test:** Estimate performance of the frozen procedure.
- Include imputation, scaling, PCA, vocabulary fitting, and feature selection inside the pipeline.
- Generate synthetic samples and augmented training copies only after splitting.
- A preprocessing step can leak information even when it does not use target labels.
- Looking repeatedly at the test set and changing the model turns it into validation data.
- If that happens, a fresh final assessment is needed.

### 3.3 Choose the split that answers the question

| Split | Appropriate question | Common failure |
|---|---|---|
| Random holdout | New independent samples from a similar population | Related records appear in both sets |
| Stratified split | Preserve class proportions across folds | Stratification alone does not protect patient groups |
| Group split | New patients, hospitals, molecule families, or devices | Groups are defined too narrowly |
| Time split | Predict observations acquired later | Future data enter preprocessing or features |
| Leave-one-out | Train on nearly all observations in a small independent dataset | High cost; estimates can still be variable |
| Held-out classes | Recognize classes absent from representation training | Pair construction exposes the supposedly novel classes |

- Example: Split patients before dividing their ECG windows.
- Example: A new-hospital claim needs a hospital-based test.
- Example: Drug generalization may require chemical-family or scaffold groups.
- Grouping and chronological constraints may be needed together.
- A difficult split is useful when it matches the real task.
- A convenient random split can answer the wrong question very precisely.

#### Cross-validation

- Split development data into $K$ folds.
- Train on $K-1$ folds and validate on the remaining fold.
- Repeat until each fold has served as validation.
- Common starting choices are 5 or 10 folds, subject to dataset structure.
- Larger $K$ means **more** training data per fit, smaller validation folds, and more fits.
- AUC cannot be calculated within a fold containing only one class.
- Report mean fold scores and variation when appropriate.
- Pooled out-of-fold predictions answer a related but sometimes different question.
- For nonlinear metrics such as AUC, pooled scores need not equal average fold scores.
- **Nested CV:** Tune in inner folds; estimate the full selection procedure in outer folds.
- Do not report the winning inner-CV score as an unbiased final performance estimate.
- After selection, refit the chosen procedure on the available development data.
- Refitting does not create a new independent performance estimate.

### 3.4 Evaluate regression

- **Slides:** L03.
- Residual: $e_i=y_i-\hat y_i$.
- Positive residual: The model underpredicted that observation.

| Metric | Formula | Interpretation |
|---|---|---|
| RSS | $\sum_i e_i^2$ | Total squared error; grows with sample count |
| MSE | $\frac1n\sum_i e_i^2$ | Mean squared error; squared target units |
| RMSE | $\sqrt{\frac1n\sum_i e_i^2}$ | Original target units; emphasizes large errors |
| MAE | $\frac1n\sum_i\lvert e_i\rvert$ | Original target units; less emphasis on extreme errors |
| $R^2$ | $1-\mathrm{RSS}/\sum_i(y_i-\bar y)^2$ | Improvement relative to the evaluation-set mean |
| RSE / SEE | $\sqrt{\mathrm{RSS}/(n-q)}$ | Residual-scale estimate in a fitted linear model |

- For RSE, $q$ counts estimated coefficients, including the intercept.
- $R^2=1$: Perfect predictions.
- $R^2=0$: Same squared error as predicting the evaluation-set mean.
- $R^2<0$: Worse than that mean benchmark.
- Constant targets make the ordinary $R^2$ denominator zero.
- Training $R^2$ alone does not establish generalization.
- MAE and RMSE can rank models differently.

#### Read diagnostic plots

- **Residuals versus fitted values:** Look for a roughly patternless band around zero.
- **Curved residual pattern:** The fitted functional form may be inadequate.
- **Funnel shape:** Error variance may depend on predicted magnitude.
- **Residuals versus time:** Check dependence or systematic temporal patterns.
- **Q–Q plot:** Compare residual quantiles with a reference distribution.
- A straight normal Q–Q pattern supports approximate normality; it does not prove all assumptions.
- Inspect plots even when summary statistics look good.

### 3.5 Evaluate classification

- **Slides:** L05; L19.
- First define which class is “positive.”

| Actual class ↓ / Predicted class → | Positive | Negative |
|---|---|---|
| Positive | True positive, TP | False negative, FN |
| Negative | False positive, FP | True negative, TN |

- **False positive / Type I error:** False alarm.
- **False negative / Type II error:** Missed positive.
- Their relative costs depend on the application.

| Metric | Formula | Question answered |
|---|---|---|
| Accuracy | $(TP+TN)/N$ | What fraction of all predictions are correct? |
| Error rate | $(FP+FN)/N$ | What fraction are wrong? |
| Precision / PPV | $TP/(TP+FP)$ | Among positive predictions, how many are correct? |
| Recall / sensitivity / TPR | $TP/(TP+FN)$ | Among actual positives, how many are found? |
| Specificity / TNR | $TN/(TN+FP)$ | Among actual negatives, how many are rejected? |
| False-positive rate | $FP/(FP+TN)$ | What fraction of negatives trigger false alarms? |
| Balanced accuracy | $(TPR+TNR)/2$ | How well does the model handle both classes? |
| F1 | $2TP/(2TP+FP+FN)$ | How does it balance precision and recall? |

- F1 is a useful extension of the precision–recall discussion.
- F1 ignores true negatives.
- Zero denominators require explicit handling; the metric may be undefined.

$$
\mathrm{MCC}=\frac{TP\cdot TN-FP\cdot FN}
{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}.
$$

- **MCC = 1:** Perfect agreement.
- **MCC = 0:** No correlation, when the denominator is nonzero.
- **MCC = −1:** Perfectly reversed labels.
- MCC uses all four confusion-matrix counts.
- An all-negative model can have high accuracy and zero positive recall.

#### Thresholds, ROC, and precision–recall

- Lower the threshold → more positive predictions.
- Recall cannot decrease; false-positive rate cannot decrease.
- Precision often falls, but is not mathematically monotonic in the threshold.
- Choose the operational threshold on validation data using the intended error tradeoff.
- **ROC curve:** TPR on the vertical axis; FPR on the horizontal axis.
- **AUROC:** Ranking ability across thresholds.
- AUROC is the probability a random positive outranks a random negative, with ties half-counted.
- $1$: Perfect ranking. $0.5$: Chance-level ranking. $0$: Completely reversed ranking.
- AUC does not specify a threshold or verify probability calibration.
- An AUC of zero does not force MCC to be −1 at every threshold.
- **PR curve:** Precision versus recall across thresholds.
- PR evaluation is often informative when positives are rare.
- For random ranking, the population precision baseline equals positive prevalence.
- State how PR area is calculated; average precision and trapezoidal area can differ.
- Precision depends on prevalence. Performance can change in a different population.

### 3.6 Evaluate clustering

- **Slides:** L21.
- No single clustering metric establishes scientific usefulness.

| Perspective | Main question | Example tools |
|---|---|---|
| Internal geometry | Are groups cohesive and separated? | WCV, silhouette |
| External agreement | Do groups recover known labels? | Homogeneity, completeness, RI, ARI |
| Stability | Do groups recur after perturbation? | Resampling and assignment agreement |
| Model-based fit | Does a probabilistic model explain data efficiently? | Held-out likelihood, AIC, BIC |
| Downstream utility | Do groups support the intended biomedical task? | Held-out outcome prediction or expert assessment |

#### Silhouette

$$
s(i)=\frac{b(i)-a(i)}{\max\{a(i),b(i)\}}.
$$

- $a(i)$: Mean distance to other observations in the same cluster.
- $b(i)$: Smallest mean distance to observations in another cluster.
- Near $+1$: Well separated from alternative clusters.
- Near $0$: Near a boundary.
- Negative: Closer on average to another cluster.
- Inspect both the mean and per-cluster silhouette plots.
- Singleton silhouettes are commonly assigned zero by convention.
- The measure depends on features, scaling, distance, and cluster shape.
- An elbow in WCV is a heuristic, not proof of the true $K$.
- WCV decreases as $K$ increases; minimizing WCV alone favors excessive clusters.

#### Agreement with labels

- **Homogeneity:** Each cluster contains a single class, ideally.
- **Completeness:** All members of a class occupy one cluster, ideally.
- Splitting one class into many pure clusters preserves homogeneity but hurts completeness.
- Merging all classes preserves completeness but hurts homogeneity.
- Let $C$ be true classes and $Z$ be cluster assignments.
- Entropy-based definitions: $h=1-H(C\mid Z)/H(C)$ and $c=1-H(Z\mid C)/H(Z)$.
- Standard definitions handle zero-entropy cases by convention.
- **V-measure:** $V=2hc/(h+c)$, the harmonic mean at equal weighting. [V-measure reference](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.v_measure_score.html)
- A contingency matrix counts how classes distribute across clusters.
- **Rand index:** Fraction of observation pairs grouped consistently in both partitions.
- Count pairs together in both **and** pairs separate in both.
- Total unordered pairs: $n(n-1)/2$.
- **Adjusted Rand index:** Corrects pair agreement for chance.
- ARI of 1 indicates agreement; 0 is chance-level expectation; negative values are possible.
- Renaming cluster labels does not change these agreement measures.
- A stable clustering can still represent a stable artifact or batch effect.

### 3.7 Evaluate generators

- **Slides:** L27; L32.
- Evaluate both sample quality and diversity.
- Specify the generated sample count, reference data, filters, and denominator conventions.

| Check | What it measures | What it cannot establish |
|---|---|---|
| Validity | Fraction satisfying representation or domain rules | Practical usefulness |
| Uniqueness | Fraction of distinct generated samples | Biological diversity |
| Novelty | Absence from the training set | Meaningful innovation or success |
| Rule filters | Passing domain constraints | All possible failure modes |
| Internal diversity | Dissimilarity among generated samples | Quality of those samples |
| Fragment overlap | Reuse of known substructures or subsequences | Full-sample utility |
| Distribution comparison | Similarity to a reference population | Success for every individual sample |
| Goal-directed evaluation | Achievement of a specified objective | Reliability of the objective's predictor |
| Rediscovery | Recovering known examples hidden during training | Guaranteed future discovery |
| Prospective testing | Measured real-world performance | Performance beyond the tested setting |

- **KL divergence:** Compare distributions over specified outcomes or properties.
- Define the direction of comparison and handle empty bins appropriately.
- **Fréchet Inception / ChemNet distance:** Compare distributions of learned representations.
- Lower is generally better for matching the chosen reference representation.
- A poor feature extractor can produce misleading distribution comparisons.
- **Inception Score:** Favor confident predictions per sample and diverse labels across samples.

$$
\mathrm{IS}=\exp\left(\mathbb E_x\left[D_{KL}(p(y\mid x)\Vert p(y))\right]\right).
$$

- For a classifier with $K$ output classes, $1\le\mathrm{IS}\le K$.
- A high IS does not establish novelty or rule out memorization. [Inception Score analysis](https://arxiv.org/html/1801.01973v2)
- Match the evaluation classifier to the biomedical domain.
- Check goal-directed generators for exploiting errors in their scoring model.
- Hide rediscovery targets before training; time or group splits can make the test more realistic.
- For autoencoders, evaluate reconstruction on held-out inputs.
- Also evaluate the intended downstream use of the latent representation.

### 3.8 Uncertainty and calibration

- **Slides:** L17.
- **Aleatoric uncertainty:** Variability inherent in the observed process.
- **Epistemic uncertainty:** Uncertainty from limited knowledge, data, or model adequacy.
- Irreducibility is relative to the available measurements and task.
- More examples alone do not remove inherent measurement noise.

| Source | Example | Possible response |
|---|---|---|
| Experimental | Noisy sensor measurement | Improve measurement quality |
| Sparse coverage / interpolation | Few similar training patients | Collect relevant examples |
| Model mismatch | Linear model for a complex response | Improve features or model family |
| Algorithmic | Different fits from different initializations | Check stability; consider ensembles |
| Parameter estimation | Uncertain coefficients from a small sample | More informative data; regularization |

- **Architecture-based estimates:** Class probabilities, boundary distance, or ensemble disagreement.
- **Computational estimates:** Bootstrap refits, parameter perturbations, or Monte Carlo dropout.
- **Explicit outputs:** Prediction intervals, class sets, or abstention.
- Similar models can agree while sharing the same blind spot.
- Distance from a boundary is a confidence heuristic, not a validated error probability.

#### Calibration asks whether uncertainty has the right meaning

- Among predictions near 0.8, approximately 80% should be positive for a calibrated classifier.
- Reliability diagram: Predicted probability versus observed positive frequency.
- Ideal calibration lies on the diagonal.
- If predicted risk is 0.8 but observed frequency is 0.4, the model overstates positive risk there.
- For regression, check prediction-interval coverage and width.
- A 95% prediction-interval procedure should cover about 95% of outcomes under its intended conditions.
- Very wide intervals can achieve coverage while offering little practical precision.
- Good discrimination does not imply good calibration.
- Good calibration does not imply useful discrimination.

#### Recalibration

- **Histogram binning:** Replace score bins with observed outcome frequencies.
- **Platt scaling:** Fit a logistic mapping from scores to probabilities.
- **Isotonic regression:** Fit a flexible monotonic mapping.
- Fit calibration using held-out or properly cross-fitted predictions.
- Keep final test outcomes out of calibration fitting.
- Recalibration cannot repair missing predictive information or a fundamentally poor ranking.
- **Conformal prediction:** Produce prediction sets or intervals with a target coverage level.
- Standard coverage claims require conditions such as exchangeability.
- Marginal coverage does not guarantee coverage for every subgroup or individual.

### 3.9 Compare models statistically

- **Slides:** L11; L31.
- Repeated fits can vary because of data splits, sampling, and initialization.
- Compare models on the same evaluation cases when possible.
- Plot the distribution of results, not just the best score.
- Report effect size and uncertainty alongside significance.
- Define the independent unit: patient, dataset, trial, or another justified unit.

| Comparison | Common test | Key condition |
|---|---|---|
| One mean versus a reference value | One-sample t-test | Independent observations and appropriate normality conditions |
| Two independent means | Student's two-sample t-test | Independence, normality conditions, equal variances |
| Two independent means with unequal variances | Welch's t-test | Independence and appropriate mean-inference conditions |
| Paired numerical outcomes | Paired t-test | Independent pairs; approximately normal differences for small samples |
| Paired outcomes without normality | Wilcoxon signed-rank | Rank-based; symmetry matters for a location-shift interpretation |
| Two independent distributions | Mann–Whitney U | Independence; not generally just a test of medians |
| Two classifiers on the same cases | McNemar | Paired correct/incorrect outcomes |
| More than two independent groups | ANOVA or Kruskal–Wallis | Match assumptions and the question |
| More than two models on matched datasets | Repeated-measures ANOVA or Friedman | Preserve the matched structure |

- Paired t-statistic: $t=\bar d/(s_d/\sqrt n)$.
- $d_i$: Difference within pair $i$.
- McNemar uses disagreements: model A correct / B wrong versus A wrong / B correct.
- If those counts are $b$ and $c$, an uncorrected statistic is $(b-c)^2/(b+c)$.
- Small discordant counts may call for an exact binomial version.
- Overlapping CV training sets create dependence. Fold scores are not automatically independent replicates.
- A naive t-test across folds can underestimate uncertainty.
- **p-value:** Probability of a result at least this extreme under the null and test assumptions.
- It is not the probability that the null hypothesis is true.
- Choose one-sided versus two-sided tests before examining the result.
- **Bonferroni:** Use $\alpha/m$, or adjusted $p=\min(mp,1)$, for $m$ tests.
- Bonferroni does not require independence, though it can be conservative.
- Avoid selecting the test or metric simply because it gives a smaller p-value.
- Statistical significance does not establish practical importance.

### 3.10 Improve results by diagnosing the failure

- **Slides:** L04; L12–L18; L24; L35.
- For squared-error prediction, expected error can be decomposed into bias squared, variance, and noise.
- **Bias:** Systematic mismatch in the average fitted prediction.
- **Variance:** Sensitivity of the fitted prediction to the training sample.
- **Noise:** Outcome variability not explained by the available inputs.
- These terms do not equal demographic or fairness bias.

| Observation | Likely issue to investigate | Useful next steps |
|---|---|---|
| Training and validation both poor | Underfitting, weak features, noisy labels, failed optimization | Better features; more appropriate model; inspect training |
| Training strong, validation poor | Overfitting, leakage, or distribution mismatch | Audit splits; regularize; simplify; collect representative data |
| Results change greatly across splits | Small sample or heterogeneous populations | Group-aware repeated evaluation; report variation |
| Accuracy high, minority recall low | Class imbalance or threshold mismatch | Appropriate metrics; weighting or resampling; tune threshold |
| AUC good, probabilities misleading | Miscalibration | Recalibrate on representative held-out predictions |
| Coefficients change signs across fits | Collinearity or unstable sampling | Inspect correlations; regularize; check uncertainty |
| Cluster score high, groups unhelpful | Geometry rewards irrelevant structure | Examine batch effects and downstream usefulness |
| Generated samples valid but repetitive | Mode collapse or narrow coverage | Measure diversity; revise training or sampling |
| Performance falls after deployment | Drift, pipeline changes, or new missingness | Investigate source; reassess; recalibrate or retrain |

#### Tune efficiently

- **Grid search:** Exhaustively test a specified set of combinations.
- **Random search:** Sample combinations within a search space.
- **Bayesian optimization:** Use previous trials and a surrogate to select promising settings.
- Balance exploration of uncertain regions with exploitation of promising ones.
- **Genetic search:** Mutate and recombine candidate configurations.
- **Early stopping:** Stop training based on validation behavior.
- **Successive halving / Hyperband:** Allocate more resources to stronger candidates.
- Use the same valid split design throughout the search.
- Every additional selection decision can overfit the validation process.
- Confirm improvement on independent data after choices are frozen.

### 3.11 Evaluate after deployment: drift

- **Slides:** L34.

| Drift | What changes | Example |
|---|---|---|
| Covariate drift | $P(X)$ | New scanner, device, or patient mix |
| Label drift | $P(Y)$ | Changing disease prevalence |
| Concept drift | $P(Y\mid X)$ | A treatment change alters the relationship between predictors and outcomes |

- These changes can occur together.
- Drift can be sudden, gradual, recurring, or temporary.
- Distribution change does not automatically imply worse predictive performance.
- Input stability also does not guarantee that the target relationship is stable.
- **PSI:** Compare binned reference and incoming distributions.
- With reference proportions $r_b$ and incoming proportions $a_b$:

$$
\mathrm{PSI}=\sum_b(a_b-r_b)\log\frac{a_b}{r_b}.
$$

- Use comparable bins and handle zero proportions.
- PSI depends on bin choices and monitors one distribution at a time.
- For text and images, compare meaningful properties or embeddings.
- **Domain classifier:** Predict whether a sample came from reference or new data.
- Strong held-out discrimination suggests distinguishable distributions.
- It does not directly prove that the original model has failed.
- Check outcomes, calibration, and subgroup performance when labels become available.
- Fix acquisition or processing errors before assuming retraining is the answer.
- Recalibrate when probability interpretation shifts and useful ranking remains.
- Retrain when the existing predictor no longer captures the relevant relationships.
- Updates can be periodic, trigger-based, or online.
- Evaluate each update with the same discipline as the original model.


## 4. Slide map

| Key | Supplied file | Main review locations |
|---|---|---|
| L01 | `01_Data` | 1.1–1.2: variable types, integration, transformations |
| L02 | `02_LinearRegression` | 1.2, 2.3: correlation and regression |
| L03 | `03_TrainTest` | 3.1–3.4: splitting, residuals, regression metrics |
| L04 | `04_LogisticRegression` | 2.3–2.4: nonlinear fits, regularization, logistic regression |
| L05 | `05_ClassificationErrors` | 1.11, 3.5: confusion matrices, imbalance, ROC |
| L06 | `06_Neighbors` | 1.8, 2.9: distances, KL, MDS, SNE, t-SNE |
| L07 | `07_kNN` | 2.5: nearest-neighbor prediction |
| L08 | `08_Splits` | 3.1–3.3: CV, grouping, time splits, leakage |
| L09 | `09_MultiTransformations` | 1.10, 2.6, 2.9: dimensionality, PCA, LDA, kernels |
| L10 | `10_SVM` | 2.6: margins, slack, support vectors |
| L11 | `11_Statistical` | 3.9: model comparisons and multiple testing |
| L12 | `12_Selection` | 1.10: feature selection |
| L13 | `13_Trees` | 2.7: tree construction, impurity, pruning |
| L14 | `14_FeatureImportance` | 2.16: coefficients, importance, PDP, ICE, SHAP |
| L15 | `15_Sampling` | 1.11, 2.7: sampling and boosting |
| L16 | `16_Forests` | 2.7, 3.10: ensembles, OOB, bias and variance |
| L17 | `17_Uncertainty` | 2.7, 3.8: proximity, uncertainty, calibration |
| L18 | `18_Missingness` | 1.9: missing data, outliers, isolation forests |
| L19 | `19_NaiveBayes` | 2.8, 4.2D: Bayes, likelihoods, smoothing, prevalence |
| L20 | `20_Clustering` | 2.9: k-means and hierarchical clustering |
| L21 | `21_Silhouttes` | 3.6: silhouette, homogeneity, completeness, RI/ARI |
| L22 | `22_Graphs` | 1.5, 1.8: graph storage, centrality, paths, Jaccard |
| L23 | `23_NeuralNet` | 2.10: neurons, activations, gradient descent |
| L24 | `24_Optimization` | 2.10, 3.2–3.3, 3.10: validation and tuning |
| L25 | `25_Sequence_Data` | 1.3–1.4: text, FASTA, SMILES, k-mers, time series |
| L26 | `26_Generator` | 2.11, 2.13: RNNs, LSTMs, generation, GANs |
| L27 | `27_EvalGenerator` | 3.7: generator evaluation |
| L28 | `28_Images` | 1.6: pixels, voxels, compression, image features |
| L29 | `29_Convolution` | 2.12, 4.2I: filters, CNNs, pooling |
| L30 | `30_XAI` | 2.16: local/global explanations and surrogates |
| L31 | `31_Pairs` | 1.7, 2.14, 3.9: pairs, Siamese networks, one-shot learning |
| L32 | `32_Transform` | 2.13–2.15: autoencoders, VAEs, attention, transformers |
| L34 | `34_Drift` | 3.11: drift detection and updates |
| L35 | `35_Meta` | 2.17, 3.10: transfer, multi-task, reinforcement, active learning |





