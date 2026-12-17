import pandas as pd
from sklearn.linear_model import LinearRegression

# sample data
data = {
    'prepared': [100, 120, 90, 150],
    'students': [90, 110, 80, 140],
    'waste': [12, 18, 10, 25]
}

df = pd.DataFrame(data)

X = df[['prepared', 'students']]
y = df['waste']

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[130, 115]])
print(prediction)