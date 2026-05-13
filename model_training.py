# libraries 
import pandas as pd
import pickle 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# data gathering
df = pd.read_csv('data/Advertising.csv')

# data checking
'''print(df.head())
print(df.info())
print(df.describe())'''
df = df.drop("Unnamed: 0", axis=1)

# eda 
# nothing to do here as the data is clean and ready for modeling

# data preprocessing
x = df.drop("Sales", axis=1)
y = df["Sales"]

# model training
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

# model building
model = LinearRegression()

# model fitting
model.fit(x_train, y_train)

# model evaluation


y_pred_test = model.predict(x_test)
mse_test = mean_squared_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)
print(f"Test Mean Squared Error: {mse_test}")
print(f"Test R^2 Score: {r2_test}")



y_pred_train = model.predict(x_train)
mse_train = mean_squared_error(y_train, y_pred_train)
r2_train = r2_score(y_train, y_pred_train)
print(f"Train Mean Squared Error: {mse_train}")
print(f"Train R^2 Score: {r2_train}")


# save model 
with open("model/sales_prediction_model.pkl", "wb") as f:
    pickle.dump(model, f)

