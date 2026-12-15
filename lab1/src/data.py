# Dataset creating, loading, preprocessing and test train split

# import numpy as np
# def generate_linear_funct(n=100):
#     X = np.random.randn(n,2)
#     # print(X)
#     y=(X[:,0] + X[:,1] > 0).astype(int)
#     # print(y)
#     return X,y

import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data(test_size, random_state):
    df = pd.DataFrame({
        "Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "Marks": [32, 38, 43, 50, 54, 61, 68, 73, 81, 88]
    })
    X = df[["Hours"]]# 2D
    y = df["Marks"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test 

