#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plot


# In[2]:


pip install ucimlrepo


# In[3]:


from ucimlrepo import fetch_ucirepo


# In[4]:


# fetch dataset 
#wine = fetch_ucirepo(id=186) 
  
# data (as pandas dataframes) 
#X_wine = wine.data.features 
# Y_wine = wine.data.targets 

#df = wine.data.original.copy()
#Y_wine = df["color"]

# X_all = wine.data.features.copy()
# Y_quality = wine.data.targets["quality"]

# Y_wine = X_all["color"]
# X_wine = X_all.drop(columns = ["color"])


# metadata 
# print(wine.metadata) 
  
# variable information 
# print(wine.variables)

#X_wine = np.array(X_wine, dtype = float)

# wine
#Y_wine.shape
#X_wine.shape


# In[5]:


# fetch dataset 
wine = fetch_ucirepo(id=186) 
  
# data (as pandas dataframes) 
X_wine = wine.data.features 
Y_wine = wine.data.targets 

# df = wine.data.original.copy()
# Y_wine = df["color"]

# X_all = wine.data.features.copy()
# Y_quality = wine.data.targets["quality"]

# Y_wine = X_all["color"]
# X_wine = X_all.drop(columns = ["color"])


# metadata 
# print(wine.metadata) 
  
# variable information 
# print(wine.variables)

X_wine = np.array(X_wine, dtype = float)

# wine
Y_wine.shape
X_wine.shape

len(np.where(Y_wine == 6)[0])

Y_wine = np.where((Y_wine <= 6), -1, 1)


# In[6]:


len(np.where(Y_wine == -1)[0])


# In[77]:


# Y_wine[Y_wine == 'white'] = -1
# Y_wine[Y_wine == 'red'] = 1


Y_wine = np.asarray(Y_wine, dtype=np.int64).reshape(-1, 1)

X_and_Y_wine = np.hstack((X_wine, Y_wine))


# Random seeds for 3 shuffles/trials

X_and_Y_wine_A = X_and_Y_wine.copy()
X_and_Y_wine_B = X_and_Y_wine.copy()
X_and_Y_wine_C = X_and_Y_wine.copy()

np.random.seed(7)
np.random.shuffle(X_and_Y_wine_A)


np.random.seed(11)
np.random.shuffle(X_and_Y_wine_B)


np.random.seed(13)
np.random.shuffle(X_and_Y_wine_C)


print(X_and_Y_wine_A.shape)


X_wine_shuffled_A = X_and_Y_wine_A[:,:11]
Y_wine_shuffled_A = X_and_Y_wine_A[:, 11]

X_wine_shuffled_B = X_and_Y_wine_B[:,:11]
Y_wine_shuffled_B = X_and_Y_wine_B[:, 11]

X_wine_shuffled_C = X_and_Y_wine_C[:,:11]
Y_wine_shuffled_C = X_and_Y_wine_C[:, 11]


# In[78]:


Y_wine_shuffled_A[100:106]


# In[79]:


def make_split(X, Y, train_frac, val_frac = 0.2):
    N = len(X)

    n_train = int(N * train_frac)
    n_val = int(n_train * val_frac)

    X_split = X[:n_train]
    Y_split = Y[:n_train]

    X_test = X[n_train:]
    Y_test = Y[n_train:]

    X_train = X_split[:-n_val]
    Y_train = Y_split[:-n_val]

    X_val = X_split[-n_val:]
    Y_val = Y_split[-n_val:]

    return {"X_split": X_split, 
            "Y_split": Y_split, 
            "X_test": X_test, 
            "Y_test": Y_test,
            "X_train": X_train,
            "Y_train": Y_train,
            "X_val": X_val,
            "Y_val": Y_val}


# In[80]:


wine_splits_A = {}


for part in [0.8, 0.5, 0.2]:
    wine_splits_A[int(part * 100)] = make_split(X_wine_shuffled_A, Y_wine_shuffled_A, train_frac = part)



X_wine_split_80A = wine_splits_A[80]["X_split"]
X_wine_train_80A = wine_splits_A[80]["X_train"]
X_wine_val_80A = wine_splits_A[80]["X_val"]
X_wine_test_80A = wine_splits_A[80]["X_test"]

Y_wine_split_80A = wine_splits_A[80]["Y_split"]
Y_wine_train_80A = wine_splits_A[80]["Y_train"]
Y_wine_val_80A = wine_splits_A[80]["Y_val"]
Y_wine_test_80A = wine_splits_A[80]["Y_test"]


X_wine_split_50A = wine_splits_A[50]["X_split"]
X_wine_train_50A = wine_splits_A[50]["X_train"]
X_wine_val_50A = wine_splits_A[50]["X_val"]
X_wine_test_50A = wine_splits_A[50]["X_test"]

Y_wine_split_50A = wine_splits_A[50]["Y_split"]
Y_wine_train_50A = wine_splits_A[50]["Y_train"]
Y_wine_val_50A = wine_splits_A[50]["Y_val"]
Y_wine_test_50A = wine_splits_A[50]["Y_test"]


X_wine_split_20A = wine_splits_A[20]["X_split"]
X_wine_train_20A = wine_splits_A[20]["X_train"]
X_wine_val_20A = wine_splits_A[20]["X_val"]
X_wine_test_20A = wine_splits_A[20]["X_test"]

Y_wine_split_20A = wine_splits_A[20]["Y_split"]
Y_wine_train_20A = wine_splits_A[20]["Y_train"]
Y_wine_val_20A = wine_splits_A[20]["Y_val"]
Y_wine_test_20A = wine_splits_A[20]["Y_test"]


# In[81]:


wine_splits_B = {}


for part in [0.8, 0.5, 0.2]:
    wine_splits_B[int(part * 100)] = make_split(X_wine_shuffled_B, Y_wine_shuffled_B, train_frac = part)



X_wine_split_80B = wine_splits_B[80]["X_split"]
X_wine_train_80B = wine_splits_B[80]["X_train"]
X_wine_val_80B = wine_splits_B[80]["X_val"]
X_wine_test_80B = wine_splits_B[80]["X_test"]

Y_wine_split_80B = wine_splits_B[80]["Y_split"]
Y_wine_train_80B = wine_splits_B[80]["Y_train"]
Y_wine_val_80B = wine_splits_B[80]["Y_val"]
Y_wine_test_80B = wine_splits_B[80]["Y_test"]


X_wine_split_50B = wine_splits_B[50]["X_split"]
X_wine_train_50B = wine_splits_B[50]["X_train"]
X_wine_val_50B = wine_splits_B[50]["X_val"]
X_wine_test_50B = wine_splits_B[50]["X_test"]

Y_wine_split_50B = wine_splits_B[50]["Y_split"]
Y_wine_train_50B = wine_splits_B[50]["Y_train"]
Y_wine_val_50B = wine_splits_B[50]["Y_val"]
Y_wine_test_50B = wine_splits_B[50]["Y_test"]


X_wine_split_20B = wine_splits_B[20]["X_split"]
X_wine_train_20B = wine_splits_B[20]["X_train"]
X_wine_val_20B = wine_splits_B[20]["X_val"]
X_wine_test_20B = wine_splits_B[20]["X_test"]

Y_wine_split_20B = wine_splits_B[20]["Y_split"]
Y_wine_train_20B = wine_splits_B[20]["Y_train"]
Y_wine_val_20B = wine_splits_B[20]["Y_val"]
Y_wine_test_20B = wine_splits_B[20]["Y_test"]


# In[82]:


wine_splits_C = {}


for part in [0.8, 0.5, 0.2]:
    wine_splits_C[int(part * 100)] = make_split(X_wine_shuffled_C, Y_wine_shuffled_C, train_frac = part)



X_wine_split_80C = wine_splits_C[80]["X_split"]
X_wine_train_80C = wine_splits_C[80]["X_train"]
X_wine_val_80C = wine_splits_C[80]["X_val"]
X_wine_test_80C = wine_splits_C[80]["X_test"]

Y_wine_split_80C = wine_splits_C[80]["Y_split"]
Y_wine_train_80C = wine_splits_C[80]["Y_train"]
Y_wine_val_80C = wine_splits_C[80]["Y_val"]
Y_wine_test_80C = wine_splits_C[80]["Y_test"]


X_wine_split_50C = wine_splits_C[50]["X_split"]
X_wine_train_50C = wine_splits_C[50]["X_train"]
X_wine_val_50C = wine_splits_C[50]["X_val"]
X_wine_test_50C = wine_splits_C[50]["X_test"]

Y_wine_split_50C = wine_splits_C[50]["Y_split"]
Y_wine_train_50C = wine_splits_C[50]["Y_train"]
Y_wine_val_50C = wine_splits_C[50]["Y_val"]
Y_wine_test_50C = wine_splits_C[50]["Y_test"]


X_wine_split_20C = wine_splits_C[20]["X_split"]
X_wine_train_20C = wine_splits_C[20]["X_train"]
X_wine_val_20C = wine_splits_C[20]["X_val"]
X_wine_test_20C = wine_splits_C[20]["X_test"]

Y_wine_split_20C = wine_splits_C[20]["Y_split"]
Y_wine_train_20C = wine_splits_C[20]["Y_train"]
Y_wine_val_20C = wine_splits_C[20]["Y_val"]
Y_wine_test_20C = wine_splits_C[20]["Y_test"]


# In[83]:


def feat_scale(X_train, X_val, X_test):

    X_train = np.array(X_train, dtype = float)
    X_val = np.array(X_val, dtype = float)
    X_test = np.array(X_test, dtype = float)

    # Partition 80/20
    mu = X_train.mean(axis = 0)

    sigma = X_train.std(axis = 0)
    sigma[sigma == 0] = 1

    X_train_scaled = (X_train - mu) / sigma

    X_val_scaled = (X_val - mu) / sigma

    X_test_scaled = (X_test - mu) / sigma

    return X_train_scaled, X_val_scaled, X_test_scaled


X_wine_train_80A, X_wine_val_80A, X_wine_test_80A = feat_scale(X_wine_train_80A, X_wine_val_80A, X_wine_test_80A)

X_wine_train_50A, X_wine_val_50A, X_wine_test_50A = feat_scale(X_wine_train_50A, X_wine_val_50A, X_wine_test_50A)

X_wine_train_20A, X_wine_val_20A, X_wine_test_20A = feat_scale(X_wine_train_20A, X_wine_val_20A, X_wine_test_20A)




X_wine_train_80B, X_wine_val_80B, X_wine_test_80B = feat_scale(X_wine_train_80B, X_wine_val_80B, X_wine_test_80B)

X_wine_train_50B, X_wine_val_50B, X_wine_test_50B = feat_scale(X_wine_train_50B, X_wine_val_50B, X_wine_test_50B)

X_wine_train_20B, X_wine_val_20B, X_wine_test_20B = feat_scale(X_wine_train_20B, X_wine_val_20B, X_wine_test_20B)




X_wine_train_80C, X_wine_val_80C, X_wine_test_80C = feat_scale(X_wine_train_80C, X_wine_val_80C, X_wine_test_80C)

X_wine_train_50C, X_wine_val_50C, X_wine_test_50C = feat_scale(X_wine_train_50C, X_wine_val_50C, X_wine_test_50C)

X_wine_train_20C, X_wine_val_20C, X_wine_test_20C = feat_scale(X_wine_train_20C, X_wine_val_20C, X_wine_test_20C)


# In[84]:


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def judge(a, b):
    if a != b:
        return 1
    else:
        return 0

def f_logistic(x, W, b):

    dec_b = np.dot(W.T, x) + b

    if sigmoid(dec_b) >= 0.5:
        return 1
    else:
        return -1


def calc_e(X, Y, W, b):
    e = 0
    n = len(X)
    for (xi, yi) in zip(X, Y):
        e = e + judge(yi, f_logistic(xi, W, b))

    e = e / n
   
    return e


# In[85]:


def grad_L_W_b(X, Y, W, b, lambda_):

    n = X.shape[0]
    P = sigmoid(Y * (np.dot(X, W) + b))

    delta = np.ones_like(Y) - P
                
    grad_W = -np.dot(X.T, (delta * Y)) / n + (lambda_ / n) * W

    grad_b = -np.dot(np.ones(delta.shape).T, delta * Y) / n

    return grad_W, grad_b


# In[86]:


def L_W_b(X, Y, W, b, lambda_):

    n = X.shape[0]
    
    P = sigmoid(Y * (np.dot(X, W) + b))
    eps = 1e-12
    P = np.clip(P, eps, 1 - eps)
    
    loss = -np.mean(np.dot(np.ones_like(Y).T, np.log(P))) / n + (0.5 * lambda_ / n) * np.dot(W, W)

    return loss


# In[87]:


print(type(Y_wine_train_80B), getattr(Y_wine_train_80B, "dtype", None))

Y_wine_train_80B[200:208]


# ## Logistic Regression - 80/20 Partition: Trials A, B, C

# In[88]:


def log_regress(X_train, Y_train, learning_rate):

    X_train = np.array(X_train, dtype = float)
    
    lambda_ = 0.001

    iterations = 10000

    losses = []
    W = np.zeros(X_train.shape[1])
    b = 0.0
        
    for i in range(iterations):

            grad_W, grad_b = grad_L_W_b(X_train, Y_train, W, b, lambda_)

            W = W - learning_rate * grad_W

            b = b - learning_rate * grad_b

            losses.append(L_W_b(X_train, Y_train, W, b, lambda_))

    return W, b, losses




learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_80A = None
opt_train_error_80A = 1
opt_val_error_80A = 1

train_error_dict_80A = {}
val_error_dict_80A = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_80A, Y_wine_train_80A, learning_rate = rate)
    train_error_80A = calc_e(X_wine_train_80A, Y_wine_train_80A, W, b)
    val_error_80A = calc_e(X_wine_val_80A, Y_wine_val_80A, W, b)

    train_error_dict_80A[f"rate: {rate}"] = train_error_80A
    val_error_dict_80A[f"rate: {rate}"] = val_error_80A
        

    if val_error_80A < opt_val_error_80A:

        opt_val_error_80A = val_error_80A
        opt_train_error_80A = train_error_80A
        opt_learn_rate_80A = rate



print(opt_train_error_80A)
print(opt_val_error_80A)
print(opt_learn_rate_80A)

print(train_error_dict_80A)
print(val_error_dict_80A)


# In[89]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_80B = None
opt_train_error_80B = 1
opt_val_error_80B = 1

train_error_dict_80B = {}
val_error_dict_80B = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_80B, Y_wine_train_80B, learning_rate = rate)
    train_error_80B = calc_e(X_wine_train_80B, Y_wine_train_80B, W, b)
    val_error_80B = calc_e(X_wine_val_80B, Y_wine_val_80B, W, b)

    train_error_dict_80B[f"rate: {rate}"] = train_error_80B
    val_error_dict_80B[f"rate: {rate}"] = val_error_80B
        

    if val_error_80B < opt_val_error_80B:

        opt_val_error_80B = val_error_80B
        opt_train_error_80B = train_error_80B
        opt_learn_rate_80B = rate



print(opt_train_error_80B)
print(opt_val_error_80B)
print(opt_learn_rate_80B)

print(train_error_dict_80B)
print(val_error_dict_80B)


# In[90]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_80C = None
opt_train_error_80C = 1
opt_val_error_80C = 1

train_error_dict_80C = {}
val_error_dict_80C = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_80C, Y_wine_train_80C, learning_rate = rate)
    train_error_80C = calc_e(X_wine_train_80C, Y_wine_train_80C, W, b)
    val_error_80C = calc_e(X_wine_val_80C, Y_wine_val_80C, W, b)

    train_error_dict_80C[f"rate: {rate}"] = train_error_80C
    val_error_dict_80C[f"rate: {rate}"] = val_error_80C
        

    if val_error_80C < opt_val_error_80C:

        opt_val_error_80C = val_error_80C
        opt_train_error_80C = train_error_80C
        opt_learn_rate_80C = rate



print(opt_train_error_80C)
print(opt_val_error_80C)
print(opt_learn_rate_80C)

print(train_error_dict_80C)
print(val_error_dict_80C)


# In[91]:


avg_train_error_80 = (opt_train_error_80A + opt_train_error_80B + opt_train_error_80C) / 3
avg_val_error_80 = (opt_val_error_80A + opt_val_error_80B + opt_val_error_80C) / 3

print(avg_train_error_80)
print(avg_val_error_80)


# In[92]:


# Calculate testing error based on a learning rate of 0.001 for 80/20 partition


# Trial A

W_80A, b_80A, losses_80A = log_regress(X_wine_train_80A, Y_wine_train_80A, 0.001)

test_error_80A = calc_e(X_wine_test_80A, Y_wine_test_80A, W_80A, b_80A)

print(test_error_80A)


# Trial B

W_80B, b_80B, losses_80B = log_regress(X_wine_train_80B, Y_wine_train_80B, 0.001)

test_error_80B = calc_e(X_wine_test_80B, Y_wine_test_80B, W_80B, b_80B)

print(test_error_80B)

# Trial C

W_80C, b_80C, losses_80C = log_regress(X_wine_train_80C, Y_wine_train_80C, 0.001)

test_error_80C = calc_e(X_wine_test_80C, Y_wine_test_80C, W_80C, b_80C)

print(test_error_80C)



# Average testing error for 80/20 partition


avg_test_error_80 = (test_error_80A + test_error_80B + test_error_80C) / 3

print(avg_test_error_80)


# ## Logistic Regression - 50/50 Partition: Trials A, B, C

# In[93]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_50A = None
opt_train_error_50A = 1
opt_val_error_50A = 1

train_error_dict_50A = {}
val_error_dict_50A = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_50A, Y_wine_train_50A, learning_rate = rate)
    train_error_50A = calc_e(X_wine_train_50A, Y_wine_train_50A, W, b)
    val_error_50A = calc_e(X_wine_val_50A, Y_wine_val_50A, W, b)

    train_error_dict_50A[f"rate: {rate}"] = train_error_50A
    val_error_dict_50A[f"rate: {rate}"] = val_error_50A

    if val_error_50A < opt_val_error_50A:

        opt_val_error_50A = val_error_50A
        opt_train_error_50A = train_error_50A
        opt_learn_rate_50A = rate

print(opt_train_error_50A)
print(opt_val_error_50A)
print(opt_learn_rate_50A)

print(train_error_dict_50A)
print(val_error_dict_50A)


# In[94]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_50B = None
opt_train_error_50B = 1
opt_val_error_50B = 1

train_error_dict_50B = {}
val_error_dict_50B = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_50B, Y_wine_train_50B, learning_rate = rate)
    train_error_50B = calc_e(X_wine_train_50B, Y_wine_train_50B, W, b)
    val_error_50B = calc_e(X_wine_val_50B, Y_wine_val_50B, W, b)

    train_error_dict_50B[f"rate: {rate}"] = train_error_50B
    val_error_dict_50B[f"rate: {rate}"] = val_error_50B

    if val_error_50B < opt_val_error_50B:

        opt_val_error_50B = val_error_50B
        opt_train_error_50B = train_error_50B
        opt_learn_rate_50B = rate

print(opt_train_error_50B)
print(opt_val_error_50B)
print(opt_learn_rate_50B)

print(train_error_dict_50B)
print(val_error_dict_50B)


# In[95]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_50C = None
opt_train_error_50C = 1
opt_val_error_50C = 1

train_error_dict_50C = {}
val_error_dict_50C = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_50C, Y_wine_train_50C, learning_rate = rate)
    train_error_50C = calc_e(X_wine_train_50C, Y_wine_train_50C, W, b)
    val_error_50C = calc_e(X_wine_val_50C, Y_wine_val_50C, W, b)

    train_error_dict_50C[f"rate: {rate}"] = train_error_50C
    val_error_dict_50C[f"rate: {rate}"] = val_error_50C

    if val_error_50C < opt_val_error_50C:

        opt_val_error_50C = val_error_50C
        opt_train_error_50C = train_error_50C
        opt_learn_rate_50C = rate

print(opt_train_error_50C)
print(opt_val_error_50C)
print(opt_learn_rate_50C)

print(train_error_dict_50C)
print(val_error_dict_50C)


# In[96]:


avg_train_error_50 = (opt_train_error_50A + opt_train_error_50B + opt_train_error_50C) / 3
avg_val_error_50 = (opt_val_error_50A + opt_val_error_50B + opt_val_error_50C) / 3

print(avg_train_error_50)
print(avg_val_error_50)


# In[97]:


# Calculate testing error based on a learning rate of 0.001 for 50/50 partition


# Trial A

W_50A, b_50A, losses_50A = log_regress(X_wine_train_50A, Y_wine_train_50A, 0.001)

test_error_50A = calc_e(X_wine_test_50A, Y_wine_test_50A, W_50A, b_50A)

print(test_error_50A)


# Trial B

W_50B, b_50B, losses_50B = log_regress(X_wine_train_50B, Y_wine_train_50B, 0.001)

test_error_50B = calc_e(X_wine_test_50B, Y_wine_test_50B, W_50B, b_50B)

print(test_error_50B)

# Trial C

W_50C, b_50C, losses_50C = log_regress(X_wine_train_50C, Y_wine_train_50C, 0.001)

test_error_50C = calc_e(X_wine_test_50C, Y_wine_test_50C, W_50C, b_50C)

print(test_error_50C)



# Average testing error for 50/50 partition


avg_test_error_50 = (test_error_50A + test_error_50B + test_error_50C) / 3

print(avg_test_error_50)


# ## Logistic Regression - Partition 20/80: Trials A, B, C

# In[98]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_20A = None
opt_train_error_20A = 1
opt_val_error_20A = 1

train_error_dict_20A = {}
val_error_dict_20A = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_20A, Y_wine_train_20A, learning_rate = rate)
    train_error_20A = calc_e(X_wine_train_20A, Y_wine_train_20A, W, b)
    val_error_20A = calc_e(X_wine_val_20A, Y_wine_val_20A, W, b)

    train_error_dict_20A[f"rate: {rate}"] = train_error_20A
    val_error_dict_20A[f"rate: {rate}"] = val_error_20A

    if val_error_20A < opt_val_error_20A:

        opt_val_error_20A = val_error_20A
        opt_train_error_20A = train_error_20A
        opt_learn_rate_20A = rate

print(opt_train_error_20A)
print(opt_val_error_20A)
print(opt_learn_rate_20A)

print(train_error_dict_20A)
print(val_error_dict_20A)


# In[99]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_20B = None
opt_train_error_20B = 1
opt_val_error_20B = 1

train_error_dict_20B = {}
val_error_dict_20B = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_20B, Y_wine_train_20B, learning_rate = rate)
    train_error_20B = calc_e(X_wine_train_20B, Y_wine_train_20B, W, b)
    val_error_20B = calc_e(X_wine_val_20B, Y_wine_val_20B, W, b)

    train_error_dict_20B[f"rate: {rate}"] = train_error_20B
    val_error_dict_20B[f"rate: {rate}"] = val_error_20B
    
    if val_error_20B < opt_val_error_20B:

        opt_val_error_20B = val_error_20B
        opt_train_error_20B = train_error_20B
        opt_learn_rate_20B = rate

print(opt_train_error_20B)
print(opt_val_error_20B)
print(opt_learn_rate_20B)

print(train_error_dict_20B)
print(val_error_dict_20B)


# In[100]:


learning_rates = [0.0001, 0.001, 0.01, 0.1]

opt_learn_rate_20C = None
opt_train_error_20C = 1
opt_val_error_20C = 1

train_error_dict_20C = {}
val_error_dict_20C = {}

for rate in learning_rates:
    W, b, losses = log_regress(X_wine_train_20C, Y_wine_train_20C, learning_rate = rate)
    train_error_20C = calc_e(X_wine_train_20C, Y_wine_train_20C, W, b)
    val_error_20C = calc_e(X_wine_val_20C, Y_wine_val_20C, W, b)

    train_error_dict_20C[f"rate: {rate}"] = train_error_20C
    val_error_dict_20C[f"rate: {rate}"] = val_error_20C

    if val_error_20C < opt_val_error_20C:

        opt_val_error_20C = val_error_20C
        opt_train_error_20C = train_error_20C
        opt_learn_rate_20C = rate

print(opt_train_error_20C)
print(opt_val_error_20C)
print(opt_learn_rate_20C)

print(train_error_dict_20C)
print(val_error_dict_20C)


# In[101]:


avg_train_error_20 = (opt_train_error_20A + opt_train_error_20B + opt_train_error_20C) / 3
avg_val_error_20 = (opt_val_error_20A + opt_val_error_20B + opt_val_error_20C) / 3

print(avg_train_error_20)
print(avg_val_error_20)


# In[102]:


# Calculate testing error based on a learning rate of 0.01 for 20/80 partition


# Trial A

W_20A, b_20A, losses_20A = log_regress(X_wine_train_20A, Y_wine_train_20A, 0.01)

test_error_20A = calc_e(X_wine_test_20A, Y_wine_test_20A, W_20A, b_20A)

print(test_error_20A)


# Trial B

W_20B, b_20B, losses_20B = log_regress(X_wine_train_20B, Y_wine_train_20B, 0.01)

test_error_20B = calc_e(X_wine_test_20B, Y_wine_test_20B, W_20B, b_20B)

print(test_error_20B)

# Trial C

W_20C, b_20C, losses_20C = log_regress(X_wine_train_20C, Y_wine_train_20C, 0.01)

test_error_20C = calc_e(X_wine_test_20C, Y_wine_test_20C, W_20C, b_20C)

print(test_error_20C)



# Average testing error for 20/80 partition


avg_test_error_20 = (test_error_20A + test_error_20B + test_error_20C) / 3

print(avg_test_error_20)


# ## Store the averaged accuracies for train, validation, and test for each partition

# In[103]:


# Accuracies for 80/20 partition

train_acc_80 = 1 - avg_train_error_80
val_acc_80 = 1 - avg_val_error_80
test_acc_80 = 1 - avg_test_error_80


# Accuracies for 50/50 partition

train_acc_50 = 1 - avg_train_error_50
val_acc_50 = 1 - avg_val_error_50
test_acc_50 = 1 - avg_test_error_50


# Accuracies for 20/80 partition

train_acc_20 = 1 - avg_train_error_20
val_acc_20 = 1 - avg_val_error_20
test_acc_20 = 1 - avg_test_error_20


print(train_acc_80, train_acc_50, train_acc_20)
print(val_acc_80, val_acc_50, val_acc_20)
print(test_acc_80, test_acc_50, test_acc_20)


# # RBF SVM for wine Dataset: 80/20, 50/50, 20/80 partitions

# In[34]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.metrics import accuracy_score
import seaborn as sns


from collections import defaultdict


# In[35]:


def calc_error(X, Y, classifier):
    Y_pred = classifier.predict(X)
    e = 1 - accuracy_score(Y, Y_pred)

    return e


def draw_heatmap(training_errors, gamma_list, C_list):

    plt.figure(figsize = (5, 4))
    ax = sns.heatmap(training_errors, annot = True, fmt = '.3f',
                     xticklabels = gamma_list, yticklabels = C_list)
    ax.collections[0].colorbar.set_label('error')
    ax.set(xlabel = r'$\gamma$', ylabel = r'$C$')
    plt.title(r'wine Training Error w.r.t $C$ and $\gamma$')
    plt.show()


# ## RBF SVM - 80/20 Partition: Trials A, B, C

# In[36]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_80A = 1
opt_e_val_80A = 1
opt_classifier_80A = None
opt_C_80A = None
opt_gamma_80A = None

train_e_80A_dict = {}
val_e_80A_dict = {}

errors_80A = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):


        # Set classifier
        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_80A, Y_wine_train_80A)

        e_train_80A = calc_error(X_wine_train_80A, Y_wine_train_80A, classifier)
        e_val_80A = calc_error(X_wine_val_80A, Y_wine_val_80A, classifier)


        train_e_80A_dict[f"{C}|{gamma}"] = e_train_80A
        val_e_80A_dict[f"{C}|{gamma}"] = e_val_80A
        

        errors_80A[i, j] = e_val_80A

        
        if e_val_80A < opt_e_val_80A:
            
            opt_e_val_80A = e_val_80A
            opt_e_train_80A = e_train_80A
            opt_classifier_80A = classifier
            opt_C_80A = C
            opt_gamma_80A = gamma

draw_heatmap(errors_80A, gamma_list, C_list)

print(opt_classifier_80A, opt_e_val_80A, opt_e_train_80A)
print(train_e_80A_dict)
print(val_e_80A_dict)


# In[37]:


# train_error_dict_20C[f"rate: {rate}"] = train_error_20C
# val_error_dict_20C[f"rate: {rate}"] = val_error_20C

num_list = [1, 2, 3]
let_list = ["a", "b", "c"]

numlet_dict = {}

for num in num_list:
    for let in let_list:

        numlet_dict[f"{num}{let}"] = num + 6

numlet_dict


# In[38]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_80B = 1
opt_e_val_80B = 1
opt_classifier_80B = None
opt_C_80B = None
opt_gamma_80B = None


train_e_80B_dict = {}
val_e_80B_dict = {}


errors_80B = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_80B, Y_wine_train_80B)

        e_train_80B = calc_error(X_wine_train_80B, Y_wine_train_80B, classifier)
        e_val_80B = calc_error(X_wine_val_80B, Y_wine_val_80B, classifier)


        train_e_80B_dict[f"{C}|{gamma}"] = e_train_80B
        val_e_80B_dict[f"{C}|{gamma}"] = e_val_80B
        

        errors_80B[i, j] = e_val_80B

        if e_val_80B < opt_e_val_80B:
            
            opt_e_val_80B = e_val_80B
            opt_e_train_80B = e_train_80B
            opt_classifier_80B = classifier
            opt_C_80B = C
            opt_gamma_80B = gamma

draw_heatmap(errors_80B, gamma_list, C_list)

print(opt_classifier_80B, opt_e_val_80B, opt_e_train_80B)


# In[39]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_80C = 1
opt_e_val_80C = 1
opt_classifier_80C = None
opt_C_80C = None
opt_gamma_80C = None


train_e_80C_dict = {}
val_e_80C_dict = {}


errors_80C = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_80C, Y_wine_train_80C)

        e_train_80C = calc_error(X_wine_train_80C, Y_wine_train_80C, classifier)
        e_val_80C = calc_error(X_wine_val_80C, Y_wine_val_80C, classifier)


        train_e_80C_dict[f"{C}|{gamma}"] = e_train_80C
        val_e_80C_dict[f"{C}|{gamma}"] = e_val_80C
        

        errors_80C[i, j] = e_val_80C

        if e_val_80C < opt_e_val_80C:
            
            opt_e_val_80C = e_val_80C
            opt_e_train_80C = e_train_80C
            opt_classifier_80C = classifier
            opt_C_80C = C
            opt_gamma_80C = gamma

draw_heatmap(errors_80C, gamma_list, C_list)

print(opt_classifier_80C, opt_e_val_80C, opt_e_train_80C)


# In[40]:


# Find the optimal classifier/hyperparameter for 80/20 across trials A, B, C


val_e_80_dict = defaultdict(float)

for d in (val_e_80A_dict, val_e_80B_dict, val_e_80C_dict):
    for key, val in d.items():
        val_e_80_dict[key] += val / 3

val_e_80_dict = dict(val_e_80_dict)


avg_val_e_80 = (min(val_e_80_dict, key = val_e_80_dict.get), min(val_e_80_dict.values()))


avg_train_e_80 = 0.0

for d in (train_e_80A_dict, train_e_80B_dict, train_e_80C_dict):
    avg_train_e_80 += d[avg_val_e_80[0]] / 3


print(avg_val_e_80)
print(avg_train_e_80)


# ## RBF SVM - 50/50 Partition: Trials A, B, C

# In[41]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_50A = 1
opt_e_val_50A = 1
opt_classifier_50A = None
opt_C_50A = None
opt_gamma_50A = None


train_e_50A_dict = {}
val_e_50A_dict = {}


errors_50A = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_50A, Y_wine_train_50A)

        e_train_50A = calc_error(X_wine_train_50A, Y_wine_train_50A, classifier)
        e_val_50A = calc_error(X_wine_val_50A, Y_wine_val_50A, classifier)


        train_e_50A_dict[f"{C}|{gamma}"] = e_train_50A
        val_e_50A_dict[f"{C}|{gamma}"] = e_val_50A
        

        errors_50A[i, j] = e_val_50A

        if e_val_50A < opt_e_val_50A:
            
            opt_e_val_50A = e_val_50A
            opt_e_train_50A = e_train_50A
            opt_classifier_50A = classifier
            opt_C_50A = C
            opt_gamma_50A = gamma

draw_heatmap(errors_50A, gamma_list, C_list)

print(opt_classifier_50A, opt_e_val_50A, opt_e_train_50A)


# In[42]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_50B = 1
opt_e_val_50B = 1
opt_classifier_50B = None
opt_C_50B = None
opt_gamma_50B = None


train_e_50B_dict = {}
val_e_50B_dict = {}


errors_50B = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_50B, Y_wine_train_50B)

        e_train_50B = calc_error(X_wine_train_50B, Y_wine_train_50B, classifier)
        e_val_50B = calc_error(X_wine_val_50B, Y_wine_val_50B, classifier)


        train_e_50B_dict[f"{C}|{gamma}"] = e_train_50B
        val_e_50B_dict[f"{C}|{gamma}"] = e_val_50B
        

        errors_50B[i, j] = e_val_50B

        if e_val_50B < opt_e_val_50B:
            
            opt_e_val_50B = e_val_50B
            opt_e_train_50B = e_train_50B
            opt_classifier_50B = classifier
            opt_C_50B = C
            opt_gamma_50B = gamma

draw_heatmap(errors_50B, gamma_list, C_list)

print(opt_classifier_50B, opt_e_val_50B, opt_e_train_50B)


# In[43]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_50C = 1
opt_e_val_50C = 1
opt_classifier_50C = None
opt_C_50C = None
opt_gamma_50C = None


train_e_50C_dict = {}
val_e_50C_dict = {}


errors_50C = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_50C, Y_wine_train_50C)

        e_train_50C = calc_error(X_wine_train_50C, Y_wine_train_50C, classifier)
        e_val_50C = calc_error(X_wine_val_50C, Y_wine_val_50C, classifier)


        train_e_50C_dict[f"{C}|{gamma}"] = e_train_50C
        val_e_50C_dict[f"{C}|{gamma}"] = e_val_50C
        

        errors_50C[i, j] = e_val_50C

        if e_val_50C < opt_e_val_50C:
            
            opt_e_val_50C = e_val_50C
            opt_e_train_50C = e_train_50C
            opt_classifier_50C = classifier
            opt_C_50C = C
            opt_gamma_50C = gamma

draw_heatmap(errors_50C, gamma_list, C_list)

print(opt_classifier_50C, opt_e_val_50C, opt_e_train_50C)


# In[44]:


# Find the optimal classifier/hyperparameter for 50/50 across trials A, B, C


val_e_50_dict = defaultdict(float)

for d in (val_e_50A_dict, val_e_50B_dict, val_e_50C_dict):
    for key, val in d.items():
        val_e_50_dict[key] += val / 3

val_e_50_dict = dict(val_e_50_dict)


avg_val_e_50 = (min(val_e_50_dict, key = val_e_50_dict.get), min(val_e_50_dict.values()))


avg_train_e_50 = 0.0

for d in (train_e_50A_dict, train_e_50B_dict, train_e_50C_dict):
    avg_train_e_50 += d[avg_val_e_50[0]] / 3


print(avg_val_e_50)
print(avg_train_e_50)


# ## RBF SVM - 20/80 Partition: Trials A, B, C

# In[45]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_20A = 1
opt_e_val_20A = 1
opt_classifier_20A = None
opt_C_20A = None
opt_gamma_20A = None


train_e_20A_dict = {}
val_e_20A_dict = {}


errors_20A = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_20A, Y_wine_train_20A)

        e_train_20A = calc_error(X_wine_train_20A, Y_wine_train_20A, classifier)
        e_val_20A = calc_error(X_wine_val_20A, Y_wine_val_20A, classifier)


        train_e_20A_dict[f"{C}|{gamma}"] = e_train_20A
        val_e_20A_dict[f"{C}|{gamma}"] = e_val_20A
        

        errors_20A[i, j] = e_val_20A

        if e_val_20A < opt_e_val_20A:
            
            opt_e_val_20A = e_val_20A
            opt_e_train_20A = e_train_20A
            opt_classifier_20A = classifier
            opt_C_20A = C
            opt_gamma_20A = gamma

draw_heatmap(errors_20A, gamma_list, C_list)

print(opt_classifier_20A, opt_e_val_20A, opt_e_train_20A)


# In[46]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_20B = 1
opt_e_val_20B = 1
opt_classifier_20B = None
opt_C_20B = None
opt_gamma_20B = None


train_e_20B_dict = {}
val_e_20B_dict = {}


errors_20B = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_20B, Y_wine_train_20B)

        e_train_20B = calc_error(X_wine_train_20B, Y_wine_train_20B, classifier)
        e_val_20B = calc_error(X_wine_val_20B, Y_wine_val_20B, classifier)


        train_e_20B_dict[f"{C}|{gamma}"] = e_train_20B
        val_e_20B_dict[f"{C}|{gamma}"] = e_val_20B
        

        errors_20B[i, j] = e_val_20B

        if e_val_20B < opt_e_val_20B:
            
            opt_e_val_20B = e_val_20B
            opt_e_train_20B = e_train_20B
            opt_classifier_20B = classifier
            opt_C_20B = C
            opt_gamma_20B = gamma

draw_heatmap(errors_20B, gamma_list, C_list)

print(opt_classifier_20B, opt_e_val_20B, opt_e_train_20B)


# In[47]:


C_list = [1, 10, 100, 1000, 10000]
gamma_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
opt_e_train_20C = 1
opt_e_val_20C = 1
opt_classifier_20C = None
opt_C_20C = None
opt_gamma_20C = None


train_e_20C_dict = {}
val_e_20C_dict = {}


errors_20C = np.zeros((len(C_list), len(gamma_list)))

for i, C in enumerate(C_list):
    for j, gamma in enumerate(gamma_list):

        classifier = svm.SVC(kernel = 'rbf', C = C, gamma = gamma)
        classifier.fit(X_wine_train_20C, Y_wine_train_20C)

        e_train_20C = calc_error(X_wine_train_20C, Y_wine_train_20C, classifier)
        e_val_20C = calc_error(X_wine_val_20C, Y_wine_val_20C, classifier)


        train_e_20C_dict[f"{C}|{gamma}"] = e_train_20C
        val_e_20C_dict[f"{C}|{gamma}"] = e_val_20C
        

        errors_20C[i, j] = e_val_20C

        if e_val_20C < opt_e_val_20C:
            
            opt_e_val_20C = e_val_20C
            opt_e_train_20C = e_train_20C
            opt_classifier_20C = classifier
            opt_C_20C = C
            opt_gamma_20C = gamma

draw_heatmap(errors_20C, gamma_list, C_list)

print(opt_classifier_20C, opt_e_val_20C, opt_e_train_20C)


# In[48]:


# Find the optimal classifier/hyperparameter for 20/80 across trials A, B, C


val_e_20_dict = defaultdict(float)

for d in (val_e_20A_dict, val_e_20B_dict, val_e_20C_dict):
    for key, val in d.items():
        val_e_20_dict[key] += val / 3

val_e_20_dict = dict(val_e_20_dict)


avg_val_e_20 = (min(val_e_20_dict, key = val_e_20_dict.get), min(val_e_20_dict.values()))


avg_train_e_20 = 0.0

for d in (train_e_20A_dict, train_e_20B_dict, train_e_20C_dict):
    avg_train_e_20 += d[avg_val_e_20[0]] / 3


print(avg_val_e_20)
print(avg_train_e_20)


# ## Choose optimal classifier/hyperparameters across all partitions and trials for test sets

# In[49]:


val_e_dict = defaultdict(float)

for d in (val_e_80A_dict, val_e_80B_dict, val_e_80C_dict, val_e_50A_dict, val_e_50B_dict, val_e_50C_dict, val_e_20A_dict, val_e_20B_dict, val_e_20C_dict):
    for key, val in d.items():
        val_e_dict[key] += val / 9

val_e_dict = dict(val_e_dict)


avg_val_e = (min(val_e_dict, key = val_e_dict.get), min(val_e_dict.values()))


avg_train_e = 0.0

for d in (train_e_80A_dict, train_e_80B_dict, train_e_80C_dict, train_e_50A_dict, train_e_50B_dict, train_e_50C_dict, train_e_20A_dict, train_e_20B_dict, train_e_20C_dict):
    avg_train_e += d[avg_val_e[0]] / 9


print(avg_val_e)
print(avg_train_e)


# ## Apply the optimal classifier to the test sets

# In[50]:


test_80_list = [(X_wine_test_80A, Y_wine_test_80A), (X_wine_test_80B, Y_wine_test_80B), (X_wine_test_80C, Y_wine_test_80C)]
avg_test_80_error = 0.0

for (i, j) in test_80_list:
    classifier = svm.SVC(kernel = 'rbf', C = 100, gamma = 0.01)
    classifier.fit(i, j)

    avg_test_80_error += calc_error(i, j, classifier) / 3


test_50_list = [(X_wine_test_50A, Y_wine_test_50A), (X_wine_test_50B, Y_wine_test_50B), (X_wine_test_50C, Y_wine_test_50C)]
avg_test_50_error = 0.0

for (i, j) in test_50_list:
    classifier = svm.SVC(kernel = 'rbf', C = 100, gamma = 0.01)
    classifier.fit(i, j)

    avg_test_50_error += calc_error(i, j, classifier) / 3


test_20_list = [(X_wine_test_20A, Y_wine_test_20A), (X_wine_test_20B, Y_wine_test_20B), (X_wine_test_20C, Y_wine_test_20C)]
avg_test_20_error = 0.0

for (i, j) in test_20_list:
    classifier = svm.SVC(kernel = 'rbf', C = 100, gamma = 0.01)
    classifier.fit(i, j)

    avg_test_20_error += calc_error(i, j, classifier) / 3


print(avg_test_80_error, avg_test_50_error, avg_test_20_error)


# ## Store the averaged accuracies for each partition of RBF SVM

# In[51]:


# Accuracies for 80/20 partition

SVM_train_acc_80 = 1 - avg_train_e_80
SVM_val_acc_80 = 1 - avg_val_e_80[1]
SVM_test_acc_80 = 1 - avg_test_80_error


# Accuracies for 50/50 partition

SVM_train_acc_50 = 1 - avg_train_e_50
SVM_val_acc_50 = 1 - avg_val_e_50[1]
SVM_test_acc_50 = 1 - avg_test_50_error


# Accuracies for 20/80 partition

SVM_train_acc_20 = 1 - avg_train_e_20
SVM_val_acc_20 = 1 - avg_val_e_20[1]
SVM_test_acc_20 = 1 - avg_test_20_error


print(SVM_train_acc_80, SVM_train_acc_50, SVM_train_acc_20)
print(SVM_val_acc_80, SVM_val_acc_50, SVM_val_acc_20)
print(SVM_test_acc_80, SVM_test_acc_50, SVM_test_acc_20)


# # Random Forest

# In[52]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ### No need for scaling, so overwrite the scaled variables with raw data and split the data again

# In[53]:


wine_splits_A = {}


for part in [0.8, 0.5, 0.2]:
    wine_splits_A[int(part * 100)] = make_split(X_wine_shuffled_A, Y_wine_shuffled_A, train_frac = part)



X_wine_split_80A = wine_splits_A[80]["X_split"]
X_wine_train_80A = wine_splits_A[80]["X_train"]
X_wine_val_80A = wine_splits_A[80]["X_val"]
X_wine_test_80A = wine_splits_A[80]["X_test"]

Y_wine_split_80A = wine_splits_A[80]["Y_split"]
Y_wine_train_80A = wine_splits_A[80]["Y_train"]
Y_wine_val_80A = wine_splits_A[80]["Y_val"]
Y_wine_test_80A = wine_splits_A[80]["Y_test"]


X_wine_split_50A = wine_splits_A[50]["X_split"]
X_wine_train_50A = wine_splits_A[50]["X_train"]
X_wine_val_50A = wine_splits_A[50]["X_val"]
X_wine_test_50A = wine_splits_A[50]["X_test"]

Y_wine_split_50A = wine_splits_A[50]["Y_split"]
Y_wine_train_50A = wine_splits_A[50]["Y_train"]
Y_wine_val_50A = wine_splits_A[50]["Y_val"]
Y_wine_test_50A = wine_splits_A[50]["Y_test"]


X_wine_split_20A = wine_splits_A[20]["X_split"]
X_wine_train_20A = wine_splits_A[20]["X_train"]
X_wine_val_20A = wine_splits_A[20]["X_val"]
X_wine_test_20A = wine_splits_A[20]["X_test"]

Y_wine_split_20A = wine_splits_A[20]["Y_split"]
Y_wine_train_20A = wine_splits_A[20]["Y_train"]
Y_wine_val_20A = wine_splits_A[20]["Y_val"]
Y_wine_test_20A = wine_splits_A[20]["Y_test"]




wine_splits_B = {}


for part in [0.8, 0.5, 0.2]:
    wine_splits_B[int(part * 100)] = make_split(X_wine_shuffled_B, Y_wine_shuffled_B, train_frac = part)



X_wine_split_80B = wine_splits_B[80]["X_split"]
X_wine_train_80B = wine_splits_B[80]["X_train"]
X_wine_val_80B = wine_splits_B[80]["X_val"]
X_wine_test_80B = wine_splits_B[80]["X_test"]

Y_wine_split_80B = wine_splits_B[80]["Y_split"]
Y_wine_train_80B = wine_splits_B[80]["Y_train"]
Y_wine_val_80B = wine_splits_B[80]["Y_val"]
Y_wine_test_80B = wine_splits_B[80]["Y_test"]


X_wine_split_50B = wine_splits_B[50]["X_split"]
X_wine_train_50B = wine_splits_B[50]["X_train"]
X_wine_val_50B = wine_splits_B[50]["X_val"]
X_wine_test_50B = wine_splits_B[50]["X_test"]

Y_wine_split_50B = wine_splits_B[50]["Y_split"]
Y_wine_train_50B = wine_splits_B[50]["Y_train"]
Y_wine_val_50B = wine_splits_B[50]["Y_val"]
Y_wine_test_50B = wine_splits_B[50]["Y_test"]


X_wine_split_20B = wine_splits_B[20]["X_split"]
X_wine_train_20B = wine_splits_B[20]["X_train"]
X_wine_val_20B = wine_splits_B[20]["X_val"]
X_wine_test_20B = wine_splits_B[20]["X_test"]

Y_wine_split_20B = wine_splits_B[20]["Y_split"]
Y_wine_train_20B = wine_splits_B[20]["Y_train"]
Y_wine_val_20B = wine_splits_B[20]["Y_val"]
Y_wine_test_20B = wine_splits_B[20]["Y_test"]




wine_splits_C = {}


for part in [0.8, 0.5, 0.2]:
    wine_splits_C[int(part * 100)] = make_split(X_wine_shuffled_C, Y_wine_shuffled_C, train_frac = part)



X_wine_split_80C = wine_splits_C[80]["X_split"]
X_wine_train_80C = wine_splits_C[80]["X_train"]
X_wine_val_80C = wine_splits_C[80]["X_val"]
X_wine_test_80C = wine_splits_C[80]["X_test"]

Y_wine_split_80C = wine_splits_C[80]["Y_split"]
Y_wine_train_80C = wine_splits_C[80]["Y_train"]
Y_wine_val_80C = wine_splits_C[80]["Y_val"]
Y_wine_test_80C = wine_splits_C[80]["Y_test"]


X_wine_split_50C = wine_splits_C[50]["X_split"]
X_wine_train_50C = wine_splits_C[50]["X_train"]
X_wine_val_50C = wine_splits_C[50]["X_val"]
X_wine_test_50C = wine_splits_C[50]["X_test"]

Y_wine_split_50C = wine_splits_C[50]["Y_split"]
Y_wine_train_50C = wine_splits_C[50]["Y_train"]
Y_wine_val_50C = wine_splits_C[50]["Y_val"]
Y_wine_test_50C = wine_splits_C[50]["Y_test"]


X_wine_split_20C = wine_splits_C[20]["X_split"]
X_wine_train_20C = wine_splits_C[20]["X_train"]
X_wine_val_20C = wine_splits_C[20]["X_val"]
X_wine_test_20C = wine_splits_C[20]["X_test"]

Y_wine_split_20C = wine_splits_C[20]["Y_split"]
Y_wine_train_20C = wine_splits_C[20]["Y_train"]
Y_wine_val_20C = wine_splits_C[20]["Y_val"]
Y_wine_test_20C = wine_splits_C[20]["Y_test"]


# ## Random Forest - Partition 80/20: Trials A, B, C

# In[54]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_80A_dict = {}
tree_val_acc_80A_dict = {}

best_plant_80A = None
best_val_acc_80A = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_80A, Y_wine_train_80A)

            train_acc_80A = accuracy_score(Y_wine_train_80A, rand_for.predict(X_wine_train_80A))
            val_acc_80A = accuracy_score(Y_wine_val_80A, rand_for.predict(X_wine_val_80A))


            tree_train_acc_80A_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_80A
            tree_val_acc_80A_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_80A
            

            if val_acc_80A > best_val_acc_80A:
                best_val_acc_80A = val_acc_80A
                best_plant_80A = rand_for


# In[55]:


print(best_val_acc_80A)
print(best_plant_80A)


# In[56]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_80B_dict = {}
tree_val_acc_80B_dict = {}

best_plant_80B = None
best_val_acc_80B = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_80B, Y_wine_train_80B)

            train_acc_80B = accuracy_score(Y_wine_train_80B, rand_for.predict(X_wine_train_80B))
            val_acc_80B = accuracy_score(Y_wine_val_80B, rand_for.predict(X_wine_val_80B))


            tree_train_acc_80B_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_80B
            tree_val_acc_80B_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_80B
            

            if val_acc_80B > best_val_acc_80B:
                best_val_acc_80B = val_acc_80B
                best_plant_80B = rand_for


# In[57]:


print(best_val_acc_80B)
print(best_plant_80B)


# In[58]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_80C_dict = {}
tree_val_acc_80C_dict = {}

best_plant_80C = None
best_val_acc_80C = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_80C, Y_wine_train_80C)

            train_acc_80C = accuracy_score(Y_wine_train_80C, rand_for.predict(X_wine_train_80C))
            val_acc_80C = accuracy_score(Y_wine_val_80C, rand_for.predict(X_wine_val_80C))


            tree_train_acc_80C_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_80C
            tree_val_acc_80C_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_80C
            

            if val_acc_80C > best_val_acc_80C:
                best_val_acc_80C = val_acc_80C
                best_plant_80C = rand_for


# In[59]:


print(best_val_acc_80C)
print(best_plant_80C)


# In[60]:


# Find the optimal classifier/hyperparameter for 80/20 across trials A, B, C


tree_val_acc_80_dict = defaultdict(float)

for d in (tree_val_acc_80A_dict, tree_val_acc_80B_dict, tree_val_acc_80C_dict):
    for key, val in d.items():
        tree_val_acc_80_dict[key] += val / 3

tree_val_acc_80_dict = dict(tree_val_acc_80_dict)


tree_avg_val_acc_80 = (min(tree_val_acc_80_dict, key = tree_val_acc_80_dict.get), min(tree_val_acc_80_dict.values()))


tree_avg_train_acc_80 = 0.0

for d in (tree_train_acc_80A_dict, tree_train_acc_80B_dict, tree_train_acc_80C_dict):
    tree_avg_train_acc_80 += d[tree_avg_val_acc_80[0]] / 3


print(tree_avg_val_acc_80)
print(tree_avg_train_acc_80)


# ## Random Forest - Partition 50/50: Trials A, B, C

# In[61]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_50A_dict = {}
tree_val_acc_50A_dict = {}

best_plant_50A = None
best_val_acc_50A = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_50A, Y_wine_train_50A)

            train_acc_50A = accuracy_score(Y_wine_train_50A, rand_for.predict(X_wine_train_50A))
            val_acc_50A = accuracy_score(Y_wine_val_50A, rand_for.predict(X_wine_val_50A))


            tree_train_acc_50A_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_50A
            tree_val_acc_50A_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_50A
            

            if val_acc_50A > best_val_acc_50A:
                best_val_acc_50A = val_acc_50A
                best_plant_50A = rand_for


# In[62]:


print(best_val_acc_50A)
print(best_plant_50A)


# In[63]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_50B_dict = {}
tree_val_acc_50B_dict = {}

best_plant_50B = None
best_val_acc_50B = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_50B, Y_wine_train_50B)

            train_acc_50B = accuracy_score(Y_wine_train_50B, rand_for.predict(X_wine_train_50B))
            val_acc_50B = accuracy_score(Y_wine_val_50B, rand_for.predict(X_wine_val_50B))


            tree_train_acc_50B_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_50B
            tree_val_acc_50B_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_50B
            

            if val_acc_50B > best_val_acc_50B:
                best_val_acc_50B = val_acc_50B
                best_plant_50B = rand_for


# In[64]:


print(best_val_acc_50B)
print(best_plant_50B)


# In[65]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_50C_dict = {}
tree_val_acc_50C_dict = {}

best_plant_50C = None
best_val_acc_50C = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_50C, Y_wine_train_50C)

            train_acc_50C = accuracy_score(Y_wine_train_50C, rand_for.predict(X_wine_train_50C))
            val_acc_50C = accuracy_score(Y_wine_val_50C, rand_for.predict(X_wine_val_50C))


            tree_train_acc_50C_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_50C
            tree_val_acc_50C_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_50C
            

            if val_acc_50C > best_val_acc_50C:
                best_val_acc_50C = val_acc_50C
                best_plant_50C = rand_for


# In[66]:


print(best_val_acc_50C)
print(best_plant_50C)


# In[67]:


# Find the optimal classifier/hyperparameter for 50/50 across trials A, B, C


tree_val_acc_50_dict = defaultdict(float)

for d in (tree_val_acc_50A_dict, tree_val_acc_50B_dict, tree_val_acc_50C_dict):
    for key, val in d.items():
        tree_val_acc_50_dict[key] += val / 3

tree_val_acc_50_dict = dict(tree_val_acc_50_dict)


tree_avg_val_acc_50 = (min(tree_val_acc_50_dict, key = tree_val_acc_50_dict.get), min(tree_val_acc_50_dict.values()))


tree_avg_train_acc_50 = 0.0

for d in (tree_train_acc_50A_dict, tree_train_acc_50B_dict, tree_train_acc_50C_dict):
    tree_avg_train_acc_50 += d[tree_avg_val_acc_50[0]] / 3


print(tree_avg_val_acc_50)
print(tree_avg_train_acc_50)


# ## Random Forest - Partition 20/80: Trials A, B, C

# In[68]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_20A_dict = {}
tree_val_acc_20A_dict = {}

best_plant_20A = None
best_val_acc_20A = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_20A, Y_wine_train_20A)

            train_acc_20A = accuracy_score(Y_wine_train_20A, rand_for.predict(X_wine_train_20A))
            val_acc_20A = accuracy_score(Y_wine_val_20A, rand_for.predict(X_wine_val_20A))


            tree_train_acc_20A_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_20A
            tree_val_acc_20A_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_20A
            

            if val_acc_20A > best_val_acc_20A:
                best_val_acc_20A = val_acc_20A
                best_plant_20A = rand_for


# In[69]:


print(best_val_acc_20A)
print(best_plant_20A)


# In[70]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_20B_dict = {}
tree_val_acc_20B_dict = {}

best_plant_20B = None
best_val_acc_20B = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_20B, Y_wine_train_20B)

            train_acc_20B = accuracy_score(Y_wine_train_20B, rand_for.predict(X_wine_train_20B))
            val_acc_20B = accuracy_score(Y_wine_val_20B, rand_for.predict(X_wine_val_20B))


            tree_train_acc_20B_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_20B
            tree_val_acc_20B_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_20B
            

            if val_acc_20B > best_val_acc_20B:
                best_val_acc_20B = val_acc_20B
                best_plant_20B = rand_for


# In[71]:


print(best_val_acc_20B)
print(best_plant_20B)


# In[72]:


n_est = [100, 250, 500]
max_depth = [None, 5, 10, 20]
min_samp_leaf = [1, 2, 5]

tree_train_acc_20C_dict = {}
tree_val_acc_20C_dict = {}

best_plant_20C = None
best_val_acc_20C = 0.0

for egg in n_est:
    for twig in max_depth:
        for leaf in min_samp_leaf:
            
            rand_for = RandomForestClassifier(n_estimators = egg, max_depth = twig, min_samples_leaf = leaf, random_state = 0, n_jobs = -1)
            rand_for.fit(X_wine_train_20C, Y_wine_train_20C)

            train_acc_20C = accuracy_score(Y_wine_train_20C, rand_for.predict(X_wine_train_20C))
            val_acc_20C = accuracy_score(Y_wine_val_20C, rand_for.predict(X_wine_val_20C))


            tree_train_acc_20C_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = train_acc_20C
            tree_val_acc_20C_dict[f"egg:{egg}|twig:{twig}|leaf:{leaf}"] = val_acc_20C
            

            if val_acc_20C > best_val_acc_20C:
                best_val_acc_20C = val_acc_20C
                best_plant_20C = rand_for


# In[73]:


print(best_val_acc_20C)
print(best_plant_20C)


# In[74]:


# Find the optimal classifier/hyperparameter for 20/80 across trials A, B, C


tree_val_acc_20_dict = defaultdict(float)

for d in (tree_val_acc_20A_dict, tree_val_acc_20B_dict, tree_val_acc_20C_dict):
    for key, val in d.items():
        tree_val_acc_20_dict[key] += val / 3

tree_val_acc_20_dict = dict(tree_val_acc_20_dict)


tree_avg_val_acc_20 = (min(tree_val_acc_20_dict, key = tree_val_acc_20_dict.get), min(tree_val_acc_20_dict.values()))


tree_avg_train_acc_20 = 0.0

for d in (tree_train_acc_20A_dict, tree_train_acc_20B_dict, tree_train_acc_20C_dict):
    tree_avg_train_acc_20 += d[tree_avg_val_acc_20[0]] / 3


print(tree_avg_val_acc_20)
print(tree_avg_train_acc_20)


# ## Choose optimal hyperparameters across all partitions/trials for test sets

# In[75]:


tree_val_acc_dict = defaultdict(float)

for d in (tree_val_acc_80A_dict, tree_val_acc_80B_dict, tree_val_acc_80C_dict, tree_val_acc_50A_dict, tree_val_acc_50B_dict, tree_val_acc_50C_dict, tree_val_acc_20A_dict, tree_val_acc_20B_dict, tree_val_acc_20C_dict):
    for key, val in d.items():
        tree_val_acc_dict[key] += val / 9

tree_val_acc_dict = dict(tree_val_acc_dict)


tree_avg_val_acc = (min(tree_val_acc_dict, key = tree_val_acc_dict.get), min(tree_val_acc_dict.values()))


tree_avg_train_acc = 0.0

for d in (tree_train_acc_80A_dict, tree_train_acc_80B_dict, tree_train_acc_80C_dict, tree_train_acc_50A_dict, tree_train_acc_50B_dict, tree_train_acc_50C_dict, tree_train_acc_20A_dict, tree_train_acc_20B_dict, tree_train_acc_20C_dict):
    tree_avg_train_acc += d[tree_avg_val_acc[0]] / 9


print(tree_avg_val_acc)
print(tree_avg_train_acc)


# ## Apply the optimal Random Forest classifier to test sets

# In[76]:


tree_test_80_list = [(X_wine_test_80A, Y_wine_test_80A), 
                     (X_wine_test_80B, Y_wine_test_80B), 
                     (X_wine_test_80C, Y_wine_test_80C)]

tree_train_80_list = [(X_wine_train_80A, Y_wine_train_80A), 
                      (X_wine_train_80B, Y_wine_train_80B), 
                      (X_wine_train_80C, Y_wine_train_80C)]

tree_avg_test_80_acc = 0.0

for (X_train, Y_train), (X_test, Y_test) in zip(tree_train_80_list, tree_test_80_list):

    rand_for = RandomForestClassifier(n_estimators = 100, max_depth = None, min_samples_leaf = 1, random_state = 0, n_jobs = -1)
    rand_for.fit(X_train, Y_train)

    tree_avg_test_80_acc += accuracy_score(Y_test, rand_for.predict(X_test)) / 3
    

    


tree_test_50_list = [(X_wine_test_50A, Y_wine_test_50A), 
                     (X_wine_test_50B, Y_wine_test_50B), 
                     (X_wine_test_50C, Y_wine_test_50C)]

tree_train_50_list = [(X_wine_train_50A, Y_wine_train_50A), 
                      (X_wine_train_50B, Y_wine_train_50B), 
                      (X_wine_train_50C, Y_wine_train_50C)]

tree_avg_test_50_acc = 0.0

for (X_train, Y_train), (X_test, Y_test) in zip(tree_train_50_list, tree_test_50_list):
     
    rand_for = RandomForestClassifier(n_estimators = 100, max_depth = None, min_samples_leaf = 1, random_state = 0, n_jobs = -1)
    rand_for.fit(X_train, Y_train)

    tree_avg_test_50_acc += accuracy_score(Y_test, rand_for.predict(X_test)) / 3



tree_test_20_list = [(X_wine_test_20A, Y_wine_test_20A), 
                     (X_wine_test_20B, Y_wine_test_20B), 
                     (X_wine_test_20C, Y_wine_test_20C)]

tree_train_20_list = [(X_wine_train_20A, Y_wine_train_20A), 
                      (X_wine_train_20B, Y_wine_train_20B), 
                      (X_wine_train_20C, Y_wine_train_20C)]

tree_avg_test_20_acc = 0.0

for (X_train, Y_train), (X_test, Y_test) in zip(tree_train_20_list, tree_test_20_list):
    
    rand_for = RandomForestClassifier(n_estimators = 100, max_depth = None, min_samples_leaf = 1, random_state = 0, n_jobs = -1)
    rand_for.fit(X_train, Y_train)

    tree_avg_test_20_acc += accuracy_score(Y_test, rand_for.predict(X_test)) / 3


print(tree_avg_test_80_acc, tree_avg_test_50_acc, tree_avg_test_20_acc)


# In[ ]:




