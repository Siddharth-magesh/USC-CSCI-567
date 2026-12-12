# USC CSCI 567 · Machine Learning

Coursework and study materials for the University of Southern California's Fall 2026 Machine Learning course. The collection follows the progression from generalization and linear models to neural networks, transformers, reinforcement learning, and interpretability.

[Official Fall 2026 course website](https://spkreddy.org/csci567fall2026.html)

## Lecture materials

Use the lecture folders to find slides, handwritten notes, worked derivations, problem banks, and formula sheets where available.

| Lecture | Topics |
| --- | --- |
| 01 | [Generalization and evaluation](lectures/lecture_01_generalization_and_evaluation/) |
| 02 | [Optimization, regression, and the perceptron](lectures/lecture_02_optimization_regression_and_perceptron/) |
| 03 | [Overfitting, bias–variance, and regularization](lectures/lecture_03_bias_variance_and_regularization/) |
| 04 | [Kernels, double descent, and implicit regularization](lectures/lecture_04_kernels_double_descent_and_implicit_regularization/) |
| 05 | [Support vector machines and multiclass classification](lectures/lecture_05_support_vector_machines_and_multiclass_classification/) |
| 06 | [Unsupervised learning, PCA, clustering, and expectation–maximization](lectures/lecture_06_unsupervised_learning/) |
| 07 | [Neural networks and optimization](lectures/lecture_07_neural_networks_and_optimization/) |
| 08–09 | [Ensembles, self-supervised learning, attention, and transformers](lectures/lecture_08_ensembles_self_supervised_learning_and_transformers/) |
| 10 | [Scaling laws and in-context learning](lectures/lecture_10_scaling_laws_and_in_context_learning/) |
| 11 | [Reinforcement learning and bandits](lectures/lecture_11_reinforcement_learning/) |
| 12 | [Safety and interpretability](lectures/lecture_12_safety_and_interpretability/) |

## Homework

Each assignment folder contains the write-up, Python implementation, plots, and submission ZIP. Problem sets and datasets are included where available. Homework 1 and 2 also include handwritten notes. The repository copies omit student IDs.

| Assignment | Topics |
| --- | --- |
| 01 | [Linear regression, gradient descent, and stochastic gradient descent](homework/hw_01_linear_regression_and_gradient_descent/) |
| 02 | [Logistic regression, L1 and L2 regularization, and kernel methods](homework/hw_02_logistic_regression_regularization_and_kernels/) |
| 04 | [Neural networks, gradient boosting, and attention](homework/hw_04_neural_networks_boosting_and_attention/) |

The Python assignments use NumPy and Matplotlib. Run homework 1 from its assignment folder and homework 2 and 4 from their respective `code/` folders so their relative data paths resolve.

## Study and exam preparation

- [Study guides](study_guides/) include the eight-week study plan, revision notes for lectures 1–6, and [handwritten notes on risk, generalization, and linear models](study_guides/risk_generalization_and_linear_models_handwritten_notes.pdf).
- [Exam preparation](exams/) includes the [midterm practice solutions](exams/midterm_practice_solutions.pdf), final practice exam and solutions, and four formula sheets. The midterm practice questions are on the [official course schedule](https://spkreddy.org/csci567fall2026.html).

## Course project

**Sharpness-Aware Minimization (SAM) Replication** examines the results of Foret et al. (ICLR 2021) on optimization and generalization.

- [Project code on GitHub](https://github.com/Siddharth-magesh/sam-replication)
- [Project materials on Google Drive](https://drive.google.com/drive/folders/1wOFLRiyPNFpW4QuUn8iiO1OnYYE06m1H?usp=drive_link)

## Spring 2026 archive

The Spring archive includes earlier CSCI 567 materials and past exams collected for review.

- [Lecture slides](spring_2026/lectures/)
- [Discussion and problem-solving materials](spring_2026/discussions/)
- [Past exams and practice solutions](spring_2026/exams/)
- [Supplementary references](spring_2026/references/)

[Official Spring 2026 course website](https://vatsalsharan.github.io/spring26.html)

## References

[Browse the textbook PDFs](references/books/README.md)

- [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html)
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)
- [Mathematics for Machine Learning](https://mml-book.github.io/)
- [Artificial Intelligence: A Modern Approach, fourth global edition](https://aima.cs.berkeley.edu/~russell/aima/global-index.html)
- [Support-Vector Networks](references/papers/cortes_and_vapnik_support_vector_networks.pdf) by Corinna Cortes and Vladimir Vapnik. [DOI](https://doi.org/10.1007/BF00994018)

Original homework submissions are retained in `local_only/` in the local checkout. Course and third-party materials retain their original attribution and terms.
