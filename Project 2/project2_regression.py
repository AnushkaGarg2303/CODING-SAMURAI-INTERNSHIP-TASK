import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Our Simple Dataset (Advertising Spend and Sales)
data = {
    'Ad_Spend': [1000, 2000, 3000, 4000, 5000, 6000],
    'Sales': [150, 300, 400, 550, 750, 900]
}
df = pd.DataFrame(data)

# Separating X (Features) and y (Target)
# X needs to be a 2D array, hence the double brackets [[]]
X = df[['Ad_Spend']] 
y = df['Sales']

# 2. Creating and Training the Linear Regression Model
model = LinearRegression()
model.fit(X, y)

# 3. Making a Prediction (Suppose we spend 7000 Rs, what will be the predicted sales?)
new_ad_spend = [[7000]]
predicted_sales = model.predict(new_ad_spend)

print(f"Prediction: If the Ad Spend is {new_ad_spend[0][0]}, the Sales will be approximately {int(predicted_sales[0])} units!")

# 4. Plotting the Graph (Visualization)
plt.scatter(X, y, color='blue', label='Actual Sales (Historical Data)') # Dots for old data
plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line (Model Trend)') # Straight line for the model

plt.title("Advertising Spend vs Sales")
plt.xlabel("Advertising Spend (Rs)")
plt.ylabel("Sales (Units)")
plt.legend()
plt.grid(True)
plt.show()