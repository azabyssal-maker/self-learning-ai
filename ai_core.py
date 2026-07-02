import math
import random
import json

# ===========================================
#  Pure Python Neural Network (No Dependencies!)
# ===========================================

class Matrix:
    @staticmethod
    def zeros(rows, cols):
        return [[0.0] * cols for _ in range(rows)]
    
    @staticmethod
    def random(rows, cols, low=-1, high=1):
        return [[random.uniform(low, high) for _ in range(cols)] for _ in range(rows)]
    
    @staticmethod
    def dot(a, b):
        rows_a, cols_a = len(a), len(a[0])
        rows_b, cols_b = len(b), len(b[0])
        assert cols_a == rows_b
        result = [[0.0] * cols_b for _ in range(rows_a)]
        for i in range(rows_a):
            for j in range(cols_b):
                s = 0.0
                for k in range(cols_a):
                    s += a[i][k] * b[k][j]
                result[i][j] = s
        return result
    
    @staticmethod
    def add(a, b):
        rows, cols = len(a), len(a[0])
        result = [[0.0] * cols for _ in range(rows)]
        is_list = isinstance(b[0], list)
        for i in range(rows):
            for j in range(cols):
                result[i][j] = a[i][j] + (b[i][j] if is_list else b[0][j])
        return result
    
    @staticmethod
    def scale(a, s):
        return [[a[i][j] * s for j in range(len(a[0]))] for i in range(len(a))]
    
    @staticmethod
    def transpose(a):
        rows, cols = len(a), len(a[0])
        return [[a[i][j] for i in range(rows)] for j in range(cols)]
    
    @staticmethod
    def apply(a, func):
        rows, cols = len(a), len(a[0])
        return [[func(a[i][j]) for j in range(cols)] for i in range(rows)]
    
    @staticmethod
    def mul(a, b):
        rows, cols = len(a), len(a[0])
        is_list = isinstance(b[0], list)
        return [[a[i][j] * (b[i][j] if is_list else b[0][j]) for j in range(cols)] for i in range(rows)]
    
    @staticmethod
    def sub(a, b):
        rows, cols = len(a), len(a[0])
        is_list = isinstance(b[0], list)
        return [[a[i][j] - (b[i][j] if is_list else b[0][j]) for j in range(cols)] for i in range(rows)]


# ===========================================
#  Activations
# ===========================================
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-700, min(700, x))))

def sigmoid_d(x):
    s = sigmoid(x)
    return s * (1.0 - s)

def relu(x):
    return max(0.0, x)

def relu_d(x):
    return 1.0 if x > 0 else 0.0

def tanh(x):
    return math.tanh(x)

def tanh_d(x):
    return 1.0 - tanh(x) ** 2


# ===========================================
#  Layer
# ===========================================
class Layer:
    def __init__(self, inp, out, act='relu'):
        limit = math.sqrt(2.0 / inp) if act == 'relu' else math.sqrt(1.0 / inp)
        self.w = Matrix.random(inp, out, -limit, limit)
        self.b = [[0.0] * out]
        self.act_name = act
        fn = {'sigmoid': (sigmoid, sigmoid_d), 'relu': (relu, relu_d), 'tanh': (tanh, tanh_d), 'linear': (lambda x: x, lambda x: 1.0)}
        self.f, self.df = fn.get(act, (sigmoid, sigmoid_d))
        self.x = self.z = self.y = None
        self.dw = self.db = None
        self.mw = Matrix.zeros(inp, out)
        self.vw = Matrix.zeros(inp, out)
        self.mb = [[0.0] * out]
        self.vb = [[0.0] * out]
        self.t = 0
    
    def forward(self, x):
        self.x = x
        self.z = Matrix.add(Matrix.dot(x, self.w), self.b)
        self.y = Matrix.apply(self.z, self.f)
        return self.y
    
    def backward(self, grad, lr=0.01):
        # Debug shapes
        # print(f"  Layer {self.act_name}: grad_in={len(grad)}x{len(grad[0])}, w={len(self.w)}x{len(self.w[0])}, x={len(self.x)}x{len(self.x[0])}")
        dz = Matrix.apply(self.z, self.df)
        delta = Matrix.mul(grad, dz)
        self.dw = Matrix.dot(Matrix.transpose(self.x), delta)
        self.db = [[sum(delta[i][j] for i in range(len(delta)))] for j in range(len(delta[0]))]
        grad_in = Matrix.dot(delta, Matrix.transpose(self.w))
        # Adam
        b1, b2, ep = 0.9, 0.999, 1e-8
        self.t += 1
        for i in range(len(self.w)):
            for j in range(len(self.w[0])):
                self.mw[i][j] = b1 * self.mw[i][j] + (1 - b1) * self.dw[i][j]
                self.vw[i][j] = b2 * self.vw[i][j] + (1 - b2) * (self.dw[i][j] ** 2)
                mh = self.mw[i][j] / (1 - b1 ** self.t)
                vh = self.vw[i][j] / (1 - b2 ** self.t)
                self.w[i][j] -= lr * mh / (math.sqrt(vh) + ep)
        for j in range(len(self.b[0])):
            self.mb[0][j] = b1 * self.mb[0][j] + (1 - b1) * self.db[j][0]
            self.vb[0][j] = b2 * self.vb[0][j] + (1 - b2) * (self.db[j][0] ** 2)
            mh = self.mb[0][j] / (1 - b1 ** self.t)
            vh = self.vb[0][j] / (1 - b2 ** self.t)
            self.b[0][j] -= lr * mh / (math.sqrt(vh) + ep)
        return grad_in


# ===========================================
#  Neural Network
# ===========================================
class NeuralNet:
    def __init__(self, name="AI"):
        self.name = name
        self.layers = []
        self.history = []
    
    def add(self, inp, out, act='relu'):
        self.layers.append(Layer(inp, out, act))
    
    def predict(self, x):
        if not isinstance(x[0], list):
            x = [x]
        y = x
        for l in self.layers:
            y = l.forward(y)
        return y
    
    def predict_one(self, x):
        return self.predict(x)[0]
    
    def train(self, x_train, y_train, epochs=500, lr=0.01, verbose=True):
        x_train = [[x] if not isinstance(x, list) else x for x in x_train]
        # y_train: can be [[v]] or [[v1, v2, ...]]
        y_train_processed = []
        for y in y_train:
            if isinstance(y, list):
                if isinstance(y[0], list):
                    y_train_processed.append(y[0])
                else:
                    y_train_processed.append(y)
            else:
                y_train_processed.append([y])
        
        n = len(x_train)
        if n == 0: return
        output_size = len(y_train_processed[0])
        
        for ep in range(epochs):
            idx = list(range(n))
            random.shuffle(idx)
            loss = 0.0
            for i in idx:
                x = [x_train[i]]
                y = y_train_processed[i]
                out = self.predict(x)
                # MSE for multi-output
                d = [out[0][j] - y[j] for j in range(output_size)]
                loss += sum(dd * dd for dd in d) / output_size
                # grad is shape (1, output_size): one sample, multiple outputs
                grad = [[2.0 * dd / output_size for dd in d]]
                for l in reversed(self.layers):
                    grad = l.backward(grad, lr)
            loss /= n
            self.history.append(loss)
            if verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
                print(f"    Epoch {ep+1:4d}/{epochs}  Loss: {loss:.6f}")
    
    def accuracy(self, x, y):
        ok = 0
        for i in range(len(x)):
            p = self.predict_one(x[i])
            if isinstance(y[i], list):
                if p.index(max(p)) == y[i].index(max(y[i])):
                    ok += 1
            else:
                if abs(p[0] - y[i]) < 0.5:
                    ok += 1
        return ok / len(x)
    
    def save(self, path):
        data = {'name': self.name, 'history': self.history, 'layers': []}
        for l in self.layers:
            data['layers'].append({'w': l.w, 'b': l.b, 'act': l.act_name})
        with open(path, 'w') as f:
            json.dump(data, f)
        print(f"  ✅ Saved to {path}")
    
    def load(self, path):
        with open(path) as f:
            data = json.load(f)
        self.name = data['name']
        self.history = data['history']
        self.layers = []
        for ld in data['layers']:
            l = Layer(len(ld['w'][0]), len(ld['w'][0]), ld['act'])
            l.w = ld['w']; l.b = ld['b']
            self.layers.append(l)
        print(f"  ✅ Loaded from {path}")
    
    def summary(self):
        print(f"\n{'='*40}")
        print(f"  {self.name}")
        print(f"{'='*40}")
        tp = 0
        for i, l in enumerate(self.layers):
            p = len(l.w) * len(l.w[0]) + len(l.b[0])
            tp += p
            print(f"  Layer {i+1}: {len(l.w)} -> {len(l.w[0])} [{l.act_name}] ({p}p)")
        print(f"{'='*40}")
        print(f"  Total params: {tp}")
        print(f"  Trained: {len(self.history)} epochs")
        print(f"{'='*40}\n")
