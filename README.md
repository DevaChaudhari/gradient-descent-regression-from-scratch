# Gradient Descent from Scratch — Linear & Non-Linear Regression

A hands-on implementation of the core training loop behind neural networks, built with **NumPy only**: forward pass, MSE loss, hand-derived gradients and parameter updates, with no autograd or deep learning framework.

## Architecture

![Gradient Descent from Scratch architecture](docs/architecture.png)

Linear and non-linear regression trained with a hand-written NumPy loop: no autograd, no deep learning framework.

## Skills practised

- **Gradient descent by hand**: deriving and coding gradients of the MSE loss for each parameter
- **Train / validation methodology**: holding out data to tune hyperparameters honestly
- **Learning-rate tuning**: seeing divergence, healthy convergence and slow convergence happen
- **Non-linear model fitting**: applying the chain rule to optimise `y = sin(a·x)`
- **Data handling & visualisation**: pandas, NumPy, Matplotlib, Seaborn

## Project structure

```
.
├── gradient_descent_regression.ipynb   # main notebook (with outputs)
├── gd_utils.py                         # training loop + plotting helpers
├── datasets/
│   ├── Experience-Salary.csv           # experience (months) vs salary (k$)
│   └── sin_data.csv                    # noisy sine-shaped data
└── requirements.txt
```

## What's inside

### 1. Linear regression: salary vs experience
- 70 / 30 train / validation split
- Random initialisation of `yhat = b + w·x`, forward pass and initial loss (~597)
- Batch gradient descent for 20,000 epochs at five learning rates:

| Learning rate | Train MSE | Validation MSE | Behaviour |
|---|---|---|---|
| 0.1      | nan    | nan    | diverges (overshoots) |
| 0.01     | nan    | nan    | diverges |
| **0.001**| **26.59** | **27.14** | **converges, best** |
| 0.00001  | 28.49  | 29.40  | stable but slow |
| 0.000001 | 28.63  | 29.56  | very slow |

### 2. Non-linear regression: `y = sin(a·x)`
- 80 / 20 train / validation split
- Gradient derived via the chain rule:
  `∂L/∂a = -(2/n) Σ cos(a·xᵢ)(yᵢ − ŷᵢ)xᵢ`
- Result: **a ≈ 0.0164**, train MSE ≈ 0.0027, **validation MSE ≈ 0.0018**

## Key takeaways
- Every differentiable model uses the same loop: **forward → loss → gradient → update**.
- The learning rate is the most sensitive hyperparameter: too high diverges, too low wastes compute.
- A validation set is what makes hyperparameter choices trustworthy.

## Run it locally

```bash
pip install -r requirements.txt
jupyter notebook gradient_descent_regression.ipynb
```
