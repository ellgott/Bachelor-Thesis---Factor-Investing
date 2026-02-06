import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# I want something to build the testes against, so here is a simple NN with four input paramtetres
# Makes a prediction of dy days ahead


dates = []
X = []
close = []
dy = 365


with open("./TSLA.csv") as f:

    for line in f:
        if 'Open' in line:
            continue
        line = line.strip().split(',')
        dates.append(line[0])
        X.append((float(line[1]),float(line[2]),float(line[3]),float(line[6])))
        close.append(float(line[4]))


y = []

for i, pred in enumerate(close):
    y.append(close[i:i+dy])



# Want the model to predict five days ahead, ie the correct answer is y[date:date+5]


class TrialModel():

    def __init__(self, X, y):
        n = int(np.floor(len(X)*0.8))

        self.X_train, self.X_test, self.y_train, self.y_test = X[:n], X[n:], y[:n], y[n:]

        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(self.X_train)
        self.X_test = scaler.transform(self.X_test)

        self.model = MLPRegressor(
        hidden_layer_sizes=(10,),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42)


    def runTraining(self):
        self.model.fit(self.X_train, self.y_train)

    def makePrediction(self):
        y_pred = self.model.predict(self.X_test)
        return y_pred


if __name__ == '__main__':
    Trial = TrialModel(X, y)
    Trial.runTraining()
    prediction = Trial.makePrediction()

    n = int(np.floor(len(X)*0.8))
    plt.plot(dates, close)

    for i, pred in enumerate(prediction):
        
        date = dates[n+i:n+i+dy]

        if i % 50 != 0: # Just every ... prediction
            continue
        if len(date) != len(pred): # Skip the last for some reason
            continue

        plt.plot(date, pred) # A yearly prediction
    
    plt.xticks(dates[::600])
    plt.show()
