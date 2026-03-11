import numpy as np
import pickle
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Example dataset
X = np.array([1,2,3,4,5]).reshape(-1,1)
y = np.array([2,4,9,16,25])

# Polynomial transformation
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_poly, y)

# Save model
pickle.dump(model, open("pr_model.pkl", "wb"))
pickle.dump(poly, open("poly_transform.pkl", "wb"))

print("Model trained and saved successfully")