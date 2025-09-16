- Linear Regression: Assumptions, OLS, interpretation of coefficients, gradient descent perspective.
- Regularization: Ridge (L2), Lasso (L1 - feature selection property), Elastic Net - mathematical form, effect on coefficients, when to use.
- GLMs (Generalized Linear Models): Brief overview for context (e.g., Poisson regression for count data).
---
These are foundational statistical and machine learning models, primarily used for predicting a continuous outcome.

# Linear Regression

- **Concept:** A supervised learning algorithm that models the linear relationship between a dependent continuous variable ($Y$) and one or more independent variables ($X_i$). It aims to find the best-fitting straight line (or hyperplane in higher dimensions) through the data.

- **Formula:** $Y = \beta_0 + \beta_1X_1 + \beta_2X_2 + \dots + \beta_nX_n + \epsilon$
	- $\beta_0$: Intercept
	- $\beta_i$: Coefficients (slopes for each $X_i$)
	- $\epsilon$: Error term (residuals)

- **Assumptions (Key ones for OLS to be BLUE / interpretable):**
	- *Note:* OLS refers to Ordinary Least Squares and Best Linear Unbiased Estimator:
		- Best: Among the estimators the one with least variance.
		- Linear: Predicted values are linear combinations of input variables.
		- Unbiased: On average the model do not over or underestimate the true parameter value
		- Estimator: Rule/formula used to calculate estimates of the regression coefficients.
	1. **Linearity:** The relationship between $X$ and $Y$ is linear.
	2. **Independence of Residuals:** Errors are uncorrelated with each other.
	3. **Homoscedasticity:** The variance of the residuals is constant across all levels of $X$.
	4. **Normality of Residuals:** Errors are normally distributed (important for inference, less so for prediction).
	5. **No Multicollinearity:** Independent variables are not highly correlated with each other.

- **Ordinary Least Squares (OLS)**
	- **Concept:** It's the most common method to estimate the coefficients ($\beta_i$) in linear regression. OLS works by minimizing the *Sum of Squared Residuals* (SSR) which is the sum of the squared differences between the observed values and the predicted values. Essentially, it finds the line that is "closest" to all data points.
	- **Goal:** $\min \sum_{i=1}^N (Y_i - \hat{Y}_i)^2 = \min \sum_{i=1}^N (Y_i - (\beta_0 + \beta_1X_{1i} + \dots + \beta_nX_{ni}))^2$
- **Interpretation of Coefficients ($\beta_i$)**
	- A coefficient $\beta_i$ represents the expected *change in the dependent variable ($Y$) for a one-unit increase in the independent variable ($X_i$)*, holding all other independent variables constant (in a ideal situation, as in real life most variables are related somehow). 
	- $\beta_0$ (intercept) represents the expected value of $Y$ when all $X_i$ are zero.
- **Gradients Descent Perspective**
	- While OLS has a direct analytical solution (using matrix algebra), it can also be solved by iteratively using Gradient Descent.
	- **How it works:** The loss function for Linear Regression is the Mean Squared Error (MSE), which is a convex function. Gradient Descent starts with random coefficients, then repeatedly calculates the gradient (the direction of steepest ascent) of the MSE with respect to the coefficients. It then updates the coefficients by moving in the _opposite_ direction (steepest descent) by a small step determined by the learning rate. This process continues until the MSE converges to a minimum. This iterative process is crucial for more complex models where analytical solutions are not feasible.

# Regularization
- **Concept:** Techniques used to prevent overfitting by adding a penalty term to the loss function during model training. This penalty discourages the model from assigning excessively large coefficients to features, effectively shrinking their influence and making the model simpler. It balances the trade-off between bias and variance.
    
- **a) Ridge Regression (L2 Regularization)**
    
    - **Mathematical Form:** OLS Loss + $\lambda \sum_{j=1}^n \beta_j^2$
        - Adds a penalty proportional to the **sum of squared magnitudes** of the coefficients ($\beta_j^2$).
        - $\lambda$ (lambda, regularization strength): A hyperparameter controlling the strength of the penalty. $\lambda=0$ means no regularization (pure OLS).
    - **Effect on Coefficients:** Shrinks coefficients towards zero, but **doesn't force them exactly to zero**. All features remain in the model, just with reduced impact. Particularly effective in situations with multicollinearity, as it distributes the effect among correlated features.
    - **When to Use:** When you believe many features are somewhat relevant and you want to reduce variance, or if you have highly correlated features.
- **b) Lasso Regression (L1 Regularization)**
    
    - **Mathematical Form:** OLS Loss + $\lambda \sum_{j=1}^n |\beta_j|$
        - Adds a penalty proportional to the **sum of the absolute magnitudes** of the coefficients ($|\beta_j|$).
    - **Effect on Coefficients:** Can shrink coefficients **exactly to zero**, effectively performing **automatic feature selection**. This makes the model sparser and more interpretable by eliminating irrelevant features.
    - **When to Use:** When you suspect many features are irrelevant, or you need a model with built-in feature selection for interpretability or higher efficiency.
- **c) Elastic Net**
    
    - **Mathematical Form:** OLS Loss + $\lambda_1 \sum_{j=1}^n |\beta_j| + \lambda_2 \sum_{j=1}^n \beta_j^2$
        - Combines both L1 (Lasso) and L2 (Ridge) penalties.
    - **Effect on Coefficients:** Inherits the best of both: Ridge's ability to handle correlated features (shrinks them together) and Lasso's ability to perform feature selection (sets some coefficients to zero).
    - **When to Use:** When you have a large number of features, some of which are highly correlated, and you want both regularization and feature selection.

# Generalized Linear Models (GLMs)

- **Brief Overview:**
    - **Concept:** GLMs extend the concept of Linear Regression to allow for response variables ($Y$) that have error distributions other than Gaussian (normal) and for relationships that are not strictly linear.
    - **How they differ from Linear Regression:**
        1. **Random Component:** Specifies the probability distribution of the response variable (e.g., Gaussian for continuous, Binomial for binary, Poisson for counts).
        2. **Systematic Component (Linear Predictor):** Remains a linear combination of the independent variables ($X$'s), just like in linear regression.
        3. **Link Function:** A function that links the mean of the response variable to the linear predictor. This link function allows the model to handle non-linear relationships between the mean of the response and the predictors.
    - **Example: Poisson Regression for Count Data:**
        - Used when the dependent variable is a count (e.g., number of events, number of visits, number of claims).
        - **Random Component:** Poisson distribution (for counts, non-negative integers).
        - **Link Function:** Typically the natural logarithm (log link), transforming the linear prediction into the expected count. So, $\log(E[Y]) = \beta_0 + \beta_1X_1 + \dots$.
        - This allows modeling relationships where the expected count changes exponentially with the predictors, which is more natural for count data than a direct linear relationship that could predict negative counts.
    - **Other GLM Examples:** Logistic Regression (for binary outcomes, uses a logit link function and Binomial distribution), Probit Regression, Gamma Regression.