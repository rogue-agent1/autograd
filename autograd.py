#!/usr/bin/env python3
"""Automatic differentiation (reverse mode)."""
import math
class Value:
    def __init__(self,data,children=(),op=""):
        self.data=data;self.grad=0;self._backward=lambda:None
        self._prev=set(children);self._op=op
    def __add__(self,other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data+other.data,(self,other),"+")
        def _backward(): self.grad+=out.grad;other.grad+=out.grad
        out._backward=_backward;return out
    def __mul__(self,other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data*other.data,(self,other),"*")
        def _backward(): self.grad+=other.data*out.grad;other.grad+=self.data*out.grad
        out._backward=_backward;return out
    def __pow__(self,n):
        out=Value(self.data**n,(self,),f"**{n}")
        def _backward(): self.grad+=n*self.data**(n-1)*out.grad
        out._backward=_backward;return out
    def __neg__(self): return self*-1
    def __sub__(self,other): return self+(-other)
    def __truediv__(self,other): return self*other**-1
    def __radd__(self,other): return self+other
    def __rmul__(self,other): return self*other
    def tanh(self):
        t=math.tanh(self.data);out=Value(t,(self,),"tanh")
        def _backward(): self.grad+=(1-t**2)*out.grad
        out._backward=_backward;return out
    def exp(self):
        e=math.exp(self.data);out=Value(e,(self,),"exp")
        def _backward(): self.grad+=e*out.grad
        out._backward=_backward;return out
    def backward(self):
        topo=[];visited=set()
        def build(v):
            if v not in visited: visited.add(v);[build(c) for c in v._prev];topo.append(v)
        build(self);self.grad=1.0
        for v in reversed(topo): v._backward()
    def __repr__(self): return f"Value({self.data:.4f})"
if __name__=="__main__":
    x=Value(2.0);y=Value(3.0)
    z=x*y+x**2;z.backward()
    assert abs(x.grad-7.0)<1e-6  # dz/dx = y + 2x = 3 + 4 = 7
    assert abs(y.grad-2.0)<1e-6  # dz/dy = x = 2
    print(f"z={z.data}, dz/dx={x.grad}, dz/dy={y.grad}")
    a=Value(0.5);b=a.tanh();b.backward()
    print(f"tanh(0.5)={b.data:.4f}, grad={a.grad:.4f}")
    print("Autograd OK")
