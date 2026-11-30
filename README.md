<p align="center">
  <img src="covers/Cover_Front.jpg" alt="Front cover of The Codex of Machine Learning" width="420">
</p>

<h1 align="center">The Codex of Machine Learning</h1>
<p align="center"><em>Theory, Mathematics and Projects for Sixteen Classic Models</em><br>
by <strong>Mahir Absar Khan</strong> · First Edition, 2026</p>

<p align="center">
  <a href="The_Codex_of_Machine_Learning.pdf"><strong>📖 Read the book (PDF, 170 pages)</strong></a>
</p>

---

Machine learning can feel like a locked room full of Greek letters. This codex opens the door.

Inspired by Leonardo da Vinci's notebooks, every model begins with a picture from everyday life, then builds the mathematics one small step at a time, with worked examples you can check with a pencil. No background beyond school arithmetic is assumed: a high-school student can follow every page.

- **Sixteen classic models and techniques**, from linear regression to XGBoost and stacking
- **Every formula derived, not just stated**: sigmoid, log-loss, cost functions, gradient descent, backpropagation, kernels, split gains and more
- **Every symbol explained**: each formula has a *where* key underneath it, and a Symbol Dictionary sits at the back
- **About 90 illustrations** in a Renaissance-notebook style
- **16 end-to-end projects** (easy, medium and hard) with real output, and **every line of code explained** beside it
- Memory hooks, chapter summaries, a formula cheat sheet, a model chooser, a glossary and an index
- Fully clickable contents, chapter maps, cross-references and PDF bookmarks

## Contents

| Part | Chapters |
|---|---|
| **I. Foundations** | 1 What Is Machine Learning? · 2 The Mathematician's Toolkit |
| **II. Supervised Learning** | 3 Linear & Polynomial Regression · 4 Logistic Regression · 5 k-Nearest Neighbours · 6 Naive Bayes · 7 Decision Trees · 8 Support Vector Machines |
| **III. Unsupervised Learning** | 9 k-Means Clustering · 10 DBSCAN · 11 Principal Component Analysis |
| **IV. Neural Networks & Tuning** | 12 Artificial Neural Networks · 13 Hyperparameter Tuning |
| **V. Ensemble Methods** | 14 Ensembles, Bagging & Random Forests · 15 AdaBoost · 16 Gradient Boosting · 17 XGBoost · 18 Stacking |
| **Back matter** | Codex Cheat Sheet · Which Model Should I Use? · Glossary · Symbol Dictionary · Index · About the Author |

## The sixteen projects

Every script is in [`projects/`](projects), and its printed output is in [`projects/outputs/`](projects/outputs). Each one uses a fixed random seed, so your numbers will match the book.

| # | Project | Model | Level |
|---|---|---|---|
| 1 | [House Price Predictor](projects/01_linear_regression_house_prices.py) | Linear & Polynomial Regression | Easy |
| 2 | [Tumour Diagnosis Assistant](projects/02_logistic_regression_tumour_diagnosis.py) | Logistic Regression (+ softmax) | Medium |
| 3 | [Name That Flower](projects/03_knn_iris_flowers.py) | k-NN | Easy |
| 4 | [Pocket Spam Filter](projects/04_naive_bayes_spam_filter.py) | Naive Bayes | Medium |
| 5 | [Loan Approval Advisor](projects/05_decision_tree_loan_approval.py) | Decision Tree | Easy |
| 6 | [Handwritten Digit Reader](projects/06_svm_handwritten_digits.py) | SVM | Hard |
| 7 | [Mall Customer Segments](projects/07_kmeans_customer_segments.py) | k-Means | Medium |
| 8 | [City Taxi Hotspots](projects/08_dbscan_taxi_hotspots.py) | DBSCAN | Hard |
| 9 | [Squeezing Handwriting](projects/09_pca_digit_compression.py) | PCA | Medium |
| 10 | [A Neural Network from Scratch](projects/10_neural_network_from_scratch.py) | Neural Network (NumPy + scikit-learn) | Hard |
| 11 | [Tuning for Diabetes Prediction](projects/11_hyperparameter_tuning_diabetes.py) | Hyperparameter Tuning | Medium |
| 12 | [A Forest for Diagnosis](projects/12_random_forest_diagnosis.py) | Random Forest | Easy |
| 13 | [Predicting Machine Failure](projects/13_adaboost_machine_failure.py) | AdaBoost | Medium |
| 14 | [Bike-Sharing Demand](projects/14_gradient_boosting_bike_demand.py) | Gradient Boosting | Hard |
| 15 | [Credit Card Default Risk](projects/15_xgboost_credit_default.py) | XGBoost | Hard |
| 16 | [Customer Churn Committee](projects/16_stacking_customer_churn.py) | Stacking | Hard |

The projects use datasets that ship with scikit-learn, or data generated inside the script, so they run offline. Projects on medical and financial topics are teaching illustrations only, not professional advice.

### Run a project

```bash
pip install -r requirements.txt
python projects/01_linear_regression_house_prices.py
```

Charts open in a window; close it to let the script continue. Timings printed by projects 11 and 15 will differ from computer to computer.

## Repository layout

```
The_Codex_of_Machine_Learning.pdf   the finished book
covers/                             front and back covers, and the 1280×640 social preview
projects/                           the 16 project scripts, ready to run
projects/outputs/                   the exact output each script prints
requirements.txt                    libraries needed for the projects
LICENSE                             MIT License (the code)
LICENSE-BOOK.md                     all-rights-reserved terms (the book)
CITATION.cff                        citation details (powers GitHub's "Cite this repository")
book-source/                        everything needed to rebuild the book
  build.sh                          one command: figures → projects → typesetting
  main.tex, style.tex               the book's LaTeX master file and design
  chapters/                         the text of every chapter, front and back matter
  projects/                         annotated project sources (code + line-by-line explanations)
  figs_part1-4.py, figstyle.py      the scripts that draw every illustration
  covers.py                         the script that paints the covers
  social_preview.py                 the script that makes the social preview banner
  projtool.py, runner.py            turn annotated projects into code tables, outputs and figures
  prep.py, legends.py               chapter preprocessing (quotes, index) and the formula "where" keys
  figs/                             pre-rendered figures and covers
```

### Rebuild the book from source

You need Python 3, TeX Live with XeLaTeX, and the system fonts *Liberation Serif* and *DejaVu Sans Mono*.

```bash
pip install -r requirements.txt -r book-source/requirements-build.txt
cd book-source
./build.sh          # about 2 minutes; writes book-source/main.pdf
```

The build script downloads the decorative fonts (IM FELL English and Cinzel, both under the SIL Open Font License) from the Google Fonts repository.

## About the author

**Mahir Absar Khan** is an industrial and production engineer and a Research Assistant at the Computational Intelligence and Operations Laboratory. He researches machine learning and LLMs in supply chains, manufacturing, and healthcare, and has co-authored papers at ACM, ICML, IJCAI, and AAAI venues.

## Citation

If this book or its code helps your studies, teaching or research, please cite it. GitHub's **"Cite this repository"** button (in the sidebar) gives these formats automatically from [`CITATION.cff`](CITATION.cff).

**APA**

> Khan, M. A. (2026). *The codex of machine learning: Theory, mathematics and projects for sixteen classic models* (1st ed.). https://github.com/Mahir-606/The-Codex-of-Machine-Learning-By-Mahir_Absar_Khan

**BibTeX**

```bibtex
@book{khan2026codex,
  author  = {Khan, Mahir Absar},
  title   = {The Codex of Machine Learning: Theory, Mathematics and Projects for Sixteen Classic Models},
  year    = {2026},
  edition = {1st},
  url     = {https://github.com/Mahir-606/The-Codex-of-Machine-Learning-By-Mahir_Absar_Khan}
}
```

## License

This repository uses two licenses:

| Material | License |
|---|---|
| **The book**: the PDF, covers, chapter text, illustrations and the written explanations of the code | **All rights reserved** © 2026 Mahir Absar Khan. See [`LICENSE-BOOK.md`](LICENSE-BOOK.md). |
| **The code**: the project scripts in `projects/` and the build scripts in `book-source/` | **[MIT License](LICENSE)**: free to use, copy, modify and share, including commercially, as long as the copyright notice is kept. |

You are welcome to read the book here, download it for personal study, and link to this repository. To reuse the book itself beyond brief, cited quotations, please ask the author first.

<p align="center">
  <img src="covers/Cover_Back.jpg" alt="Back cover of The Codex of Machine Learning" width="320">
</p>
