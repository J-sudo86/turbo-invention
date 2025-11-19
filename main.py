import pandas
import numpy
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split


data = pandas.read_csv("study_score.csv")

x_data = data["hours"].values.reshape(-1, 1)

y_data = data["score"].values

x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.2)

model_one = LinearRegression()

model_one.fit(x_train, y_train)

y_preds = model_one.predict(x_test)

print(y_preds, y_test)

# Polynomial Regression

poly = PolynomialFeatures(degree=2)

x_poly = poly.fit_transform(x_data)

print(x_poly)

model_two = LinearRegression()

model_two.fit(x_poly, y_data)

y_preds = model_two.predict(x_poly)

print(y_preds, y_data)