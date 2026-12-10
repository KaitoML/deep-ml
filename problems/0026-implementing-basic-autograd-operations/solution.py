class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
    def __repr__(self):
        def fmt(x):
            return int(x) if float(x).is_integer() else round(x, 4)
        return f"Value(data={fmt(self.data)}, grad={fmt(self.grad)})"

    def __add__(self, other):
         # Implement addition here
        other = other if isinstance(other, Value) else Value(other)
        out = Value(data=(self.data + other.data), _children=(self, other), _op="+")

        def _backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad
        
        out._backward = _backward
        return out


    def __mul__(self, other):
        # Implement multiplication here
        other = other if isinstance(other, Value) else Value(other)
        out = Value(data=(self.data * other.data), _children=(self, other), _op="*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        
        out._backward = _backward
        return out

    def relu(self):
        # Implement ReLU here
        out = Value(data=(max(0, self.data)), _children=(self, ))

        def _backward():
            self.grad += (1 if self.data > 0 else 0) * out.grad
        
        out._backward = _backward
        return out

    def backward(self):
        # Implement backward pass here
        self.grad = 1.0

        topo = []
        seen = set()

        def _build_topo(node):
            if node not in seen:
                seen.add(node)
                for child in node._prev:
                    _build_topo(child)
                topo.append(node)
        
        _build_topo(self)
                
        for el in reversed(topo):
            el._backward()