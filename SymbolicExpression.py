#########################################################
'''
Base class to implement symbolic derivation 
Two types of operators are implemented 
    - Binary operators like '+','-','/','*'
    - Monary operators like 'sin','cos','exp'
The class BaseExpr is only a wrapper for expression trees to implement 
the base operators on the data structure. 
The implementations differs slightly from what was done in my master thesis 
as the goal of the derivation is only to compute the scalar gotten from the 
chain rule. 
'''
# Import 
import numpy as np


# Class to add monary operators, is able to evaluate scalar and construct and eval tree
class BaseMonaryOp:
    def __init__(self,name,ufunc):
        self.name,self.ufunc = name,ufunc
    def __call__(self,exprOrVal):
        if type(exprOrVal) == BaseExpr: 
            newExpr = BaseExpr()
            newExpr.tree = {'fop': self.name,'r1':exprOrVal.tree,'params':{}}
            return newExpr
        else: return self.ufunc(exprOrVal)
# Add HERE new functions as needed
Implemented_functions = {'exp':np.exp,
                         'sqrt':np.sqrt,
                         'arctan':np.arctan,
                         'log':np.log,
                         'sin':np.sin,
                         'cos':np.cos}
for k,ufunc in Implemented_functions.items():
    locals()[k] = BaseMonaryOp(k,ufunc)
# Define derivative (AFTER NAMESPACE MODIFICATION)
Deriv_functions = {'exp':lambda x,xp: xp*exp(x),
                   'sqrt':lambda x,xp: xp/(2*sqrt(x)),
                   'arctan':lambda x,xp: xp/(1 + x**2),
                   'log':lambda x,xp: xp/x,
                   'cos':lambda x,xp: -xp*sin(x),
                   'sin':lambda x,xp: xp*cos(x)}
# Recursive functions for expression tree manipulation
def _reval(tree,valueDict,OpDict): #Evaluation
    keyToEval = next(iter(tree.keys() &  ['val','var']),None)
    if keyToEval == 'var': return valueDict[tree['var']] #Reached end node
    elif keyToEval == 'val': return tree['val'] #Reached end node
    else: # Down the rabbit hole we go  
        if 'op' in [*tree.keys()]: #Binary operators
            return OpDict[tree['op']]( _reval(tree['r1'],valueDict,OpDict), _reval(tree['r2'],valueDict,OpDict))
        elif 'fop' in [*tree.keys()]: #Monary operators
            return Implemented_functions[tree['fop']]( _reval(tree['r1'],valueDict,OpDict))
        else: raise Exception('Only monary and binary operators are implemented')
def _rderiv(tree,key): #Derivation (chain rule scalar)
    keyToEval = next(iter(tree.keys() &  ['val','var']),None)
    if keyToEval == 'var': 
        newExpr,newExprDeriv = BaseExpr(tree['var']),BaseExpr()
        newExprDeriv.tree = {'val':float(key == tree['var'])} 
        return newExpr,newExprDeriv #Reached end node
    elif keyToEval == 'val': 
        newExpr,newExprDeriv = BaseExpr(),BaseExpr()
        newExpr.tree = tree
        newExprDeriv.tree = {'val':0}
        return newExpr,newExprDeriv #Reached end node
    else:
        if 'op' in [*tree.keys()]: #Binary operators
            newExpr = BaseExpr()
            newExpr.tree = tree
            return newExpr,BaseExpr.DerivOpDict[tree['op']](*_rderiv(tree['r1'],key),*_rderiv(tree['r2'],key))
        elif 'fop' in [*tree.keys()]: #Monary operators
            newExpr = BaseExpr()
            newExpr.tree = tree
            return newExpr,Deriv_functions[tree['fop']](*_rderiv(tree['r1'],key))
def _rstringeval(tree): #String evaluation
    keyToEval = next(iter(tree.keys() &  ['val','var']),None)
    if keyToEval == 'var': return str(tree['var']) #Reached end node
    elif keyToEval == 'val': return str(tree['val']) #Reached end node
    else: # Down the rabbit hole we go  
        if 'op' in [*tree.keys()]: #Binary operators
            return f"({_rstringeval(tree['r1'])}{tree['op']}{_rstringeval(tree['r2'])})"
        elif 'fop' in [*tree.keys()]: #Monary operators
            return f"{tree['fop']}({_rstringeval(tree['r1'])})"
        else: raise Exception('Only monary and binary operators are implemented')
def _rsimplify(Expr): #Simplification of trivial operations
    keyToEval = next(iter(Expr.tree.keys() &  ['val','var']),None)
    if keyToEval == 'var': 
        newExpr = BaseExpr(Expr.tree['var'])
        return newExpr #Reached end node
    elif keyToEval == 'val': 
        newExpr = BaseExpr() ; newExpr.tree = Expr.tree
        return newExpr #Reached end node
    else:
        newExpr = BaseExpr()
        r1_Expr = BaseExpr() ; r1_Expr.tree = Expr.tree['r1']
        r1 = _rsimplify(r1_Expr)  
        if 'op' in [*Expr.tree.keys()]: #Binary operators
            r2_Expr = BaseExpr() ; r2_Expr.tree = Expr.tree['r2']
            r2 = _rsimplify(r2_Expr)  
            if ('val' in r1.tree) and ('val' in r2.tree): #If only values, evaluate
                newExpr.tree = {'val':BaseExpr.OpDict[Expr.tree['op']](r1.tree['val'],r2.tree['val'])}
                return newExpr
            if Expr.tree['op'] == '+': #If r1 or r2 is null, reduce to only one tree
                if r1.tree == {'val':0}: newExpr.tree = r2.tree ; return newExpr
                if r2.tree == {'val':0}: newExpr.tree = r1.tree ; return newExpr
            if Expr.tree['op'] == '-' and (r2.tree == {'val':0}): newExpr.tree = r1.tree ;  return newExpr 
            if Expr.tree['op'] == '*': #If r1 or r2 is null, reduce to val, if equal to 1, reduce to one tree
                if (r1.tree == {'val':0}) or (r2.tree == {'val':0}): newExpr.tree = {'val':0} ; return newExpr
                if (r1.tree == {'val':1.0}): newExpr.tree = r2.tree ; return newExpr
                if (r2.tree == {'val':1.0}): newExpr.tree = r1.tree ; return newExpr
            if Expr.tree['op'] == '*': #If r1 is null, reduce to null
                if (r1.tree == {'val':0}): newExpr.tree = {'val':0} ; return newExpr
            if Expr.tree['op'] == '/': #If r1 is null, reduce to null
                if (r1.tree == {'val':0}): newExpr.tree = {'val':0} ; return newExpr
            return BaseExpr.OpDict[Expr.tree['op']](r1,r2)   # No modifications on the tree
        elif 'fop' in [*Expr.tree.keys()]: #If we only have a scalar and a monary op, eval directly
            if 'val' in r1.tree.keys(): return Implemented_functions[Expr.tree['fop']](r1.tree['val'])
            else: 
                newExpr = BaseExpr()
                newExpr.tree = {'fop':Expr.tree['fop'], 'r1':r1.tree}
                return newExpr #No modifications on the tree
            
# Class to manipulate the expression tree
class BaseExpr:
    OpDict = {'+':lambda x,y:x+y,
              '-':lambda x,y:x-y,
              '*':lambda x,y:x*y,
              '/':lambda x,y:x/y,
              '^':lambda x,y:x**y}
    DerivOpDict = {'+':lambda x,xp,y,yp: xp + yp,
                   '-':lambda x,xp,y,yp: xp - yp,
                   '*':lambda x,xp,y,yp: xp*y + x*yp,
                   '/':lambda x,xp,y,yp: (xp*y - x*yp)/(y**2),
                   '^':lambda x,xp,y,yp: xp*y*(x**(y-1))}# + yp*log(x)*x**y }

    def __init__(self,name=''):
        self.tree = {'var':name}
    def __call__(self,valueDict):
        return _reval(self.tree,valueDict,BaseExpr.OpDict)
    def __str__(self):
        return _rstringeval(self.tree)
    def dX(self,key):
        newExpr = _rderiv(self.tree,key)[1]
        simplified = _rsimplify(newExpr)
        return simplified
    def dU(self,key):
        newExpr = _rderiv(self.tree,key)[1]
        simplified = _rsimplify(newExpr)
        return simplified
    ### Overload the base operators
    def __add__(self,other):
        newExpr = BaseExpr()
        if type(other) != BaseExpr: newExpr.tree = {'op':'+','r1':self.tree,'r2':{'val':other}}
        else: newExpr.tree = {'op':'+','r1':self.tree,'r2':other.tree}
        return newExpr
    def __radd__(self, other):
        return self.__add__(other)
    def __sub__(self,other):
        newExpr = BaseExpr()
        if type(other) != BaseExpr: newExpr.tree = {'op':'-','r1':self.tree,'r2':{'val':other}}
        else:  newExpr.tree = {'op':'-','r1':self.tree,'r2':other.tree}
        return newExpr
    def __rsub__(self,other):
        newExpr = BaseExpr()
        if type(other) != BaseExpr: newExpr.tree = {'op':'-','r1':{'val':other},'r2':self.tree}
        else:  newExpr.tree = {'op':'-','r1':other.tree,'r2':self.tree}
        return newExpr
    def __neg__(self):
        newExpr = BaseExpr()
        newExpr.tree = {'op':'-','r1':{'val':0},'r2':self.tree}
        return newExpr
    def __mul__(self,other):
        newExpr = BaseExpr()
        if type(other) != BaseExpr: newExpr.tree = {'op':'*','r1':self.tree,'r2':{'val':other}}
        else:  newExpr.tree = {'op':'*','r1':self.tree,'r2':other.tree}
        return newExpr
    def __rmul__(self,other):
        return self.__mul__(other)
    def __truediv__(self,other):
        newExpr = BaseExpr()
        if type(other) != BaseExpr: newExpr.tree = {'op':'/','r1':self.tree,'r2':{'val':other}}
        else:  newExpr.tree = {'op':'/','r1':self.tree,'r2':other.tree}
        return newExpr
    def __rtruediv__(self,other):
        newExpr = BaseExpr()
        if type(other) != BaseExpr: newExpr.tree = {'op':'/','r1':{'val':other},'r2':self.tree}
        else: newExpr.tree = {'op':'/','r1':other.tree,'r2':self.tree}
        return newExpr
    def __pow__(self,other):
        newExpr = BaseExpr()
        if type(other) == BaseExpr: newExpr.tree = {'op':'^','r1':self.tree,'r2':other.tree}
        else: newExpr.tree = {'op':'^','r1':self.tree,'r2':{'val':other}}
        return newExpr
    
if __name__ == '__main__':
    # Init symbolic quantities
    var0,var1,var2 = BaseExpr('v0'),BaseExpr('v1'),BaseExpr('v2')
    # Create Expression
    Expr = 2*var0 + var1/(-var2) + sqrt(var0)*var1 
    print('Expression: ',Expr)
    # Partial derivative
    dvar0Expr = _rderiv(Expr.tree,'v0')[1]
    dvar0ExprSimple = _rsimplify(dvar0Expr)
    print('dvar0:', dvar0Expr)
    print('dvar0ExprSimple:', dvar0ExprSimple)
    # Evaluation
    value_dict = {'v0':1,'v1':2,'v2':4}
    print('Eval Expr',Expr(value_dict))
    print('dvar0 Eval',Expr.dX('v0')(value_dict))