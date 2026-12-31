"""Bounded interpreter for student policies, v2. No Python exec, imports, or I/O."""
import ast
import math


SCHEMA = "masala-inventive-policy-v2"


class PolicyError(ValueError):
    pass


class _Return(Exception):
    def __init__(self, value): self.value = value


class _Break(Exception): pass
class _Continue(Exception): pass


def policy_fingerprint(source, ignore_numbers=False):
    """Triage signature, not a novelty score: ignore local names and formatting."""
    import hashlib
    checked=Policy(source)
    tree=ast.parse(source);names={};reserved=checked.calls|{'obs','policy'}
    class Normalize(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id not in reserved:
                names.setdefault(node.id,'variable_'+str(len(names)))
                node.id=names[node.id]
            return node
        def visit_Constant(self,node):
            if ignore_numbers and type(node.value) in (int,float):node.value=0
            return node
    return hashlib.sha256(ast.dump(Normalize().visit(tree),include_attributes=False).encode()).hexdigest()


def bounded(value, depth=0, budget=None):
    if budget is None: budget=[20000]
    budget[0]-=1
    if budget[0]<0: raise PolicyError('value size limit')
    if depth > 20: raise PolicyError('value nesting limit')
    if value is None or type(value) is bool: return value
    if type(value) in (int, float):
        if abs(value) > 1e12 or not math.isfinite(value): raise PolicyError('numeric limit')
    elif isinstance(value, str):
        if len(value) > 4096: raise PolicyError('string limit')
    elif isinstance(value, (list, tuple, dict)):
        if len(value) > 4096: raise PolicyError('collection limit')
        for x in (value.items() if isinstance(value, dict) else value): bounded(x, depth+1,budget)
    else: raise PolicyError('unsupported value')
    return value


class Policy:
    """Compile only the accepted syntax, then interpret with a fresh step budget."""
    def __init__(self, source, max_steps=20000):
        if type(max_steps) is not int or not 1<=max_steps<=100000:raise PolicyError('step budget')
        if not isinstance(source, str) or len(source) > 16000: raise PolicyError('source limit')
        try: tree = ast.parse(source)
        except (SyntaxError, ValueError) as e: raise PolicyError(str(e)) from e
        if len(list(ast.walk(tree))) > 2000: raise PolicyError('syntax node limit')
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise PolicyError('provide exactly def policy(obs)')
        fn = tree.body[0]
        if fn.name != 'policy' or fn.decorator_list or fn.returns or fn.type_comment:
            raise PolicyError('invalid policy definition')
        a = fn.args
        if a.posonlyargs or a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.kw_defaults:
            raise PolicyError('policy takes one positional argument')
        if len(a.args) != 1 or a.args[0].arg != 'obs' or a.args[0].annotation:
            raise PolicyError('policy takes obs')
        allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign,
            ast.AugAssign, ast.Return, ast.If, ast.For, ast.While, ast.Break, ast.Continue,
            ast.Pass, ast.Expr, ast.Constant, ast.Name, ast.Load, ast.Store,
            ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice, ast.BinOp,
            ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
            ast.ListComp, ast.comprehension, ast.Attribute, ast.Add, ast.Sub, ast.Mult,
            ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Not,
            ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
            ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)
        self.calls = {'len','min','max','sum','abs','round','sorted','range','int','float','bool','list','tuple'}
        method_nodes={id(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('get','append')}
        for node in ast.walk(tree):
            if not isinstance(node, allowed): raise PolicyError('unsupported syntax: '+type(node).__name__)
            if isinstance(node, ast.Name) and node.id.startswith('_'): raise PolicyError('private name')
            if isinstance(node, ast.Call):
                named=isinstance(node.func,ast.Name) and node.func.id in self.calls
                method=isinstance(node.func,ast.Attribute) and id(node.func) in method_nodes
                if not (named or method) or node.keywords:
                    raise PolicyError('call is not allowed')
            if isinstance(node,ast.Attribute) and id(node) not in method_nodes:raise PolicyError('attribute access is not allowed')
            if isinstance(node, ast.FunctionDef) and node is not fn: raise PolicyError('nested function')
            if isinstance(node, ast.Constant): bounded(node.value)
            if isinstance(node, ast.ListComp) and (len(node.generators)!=1 or node.generators[0].is_async):
                raise PolicyError('one synchronous comprehension only')
        self.body, self.max_steps = fn.body, max_steps

    def __call__(self, obs):
        import copy
        self.remaining = self.max_steps
        env = {'obs':copy.deepcopy(bounded(obs))}
        try:
            self.block(self.body, env)
        except _Return as result:
            value = bounded(result.value)
            if not isinstance(value, dict): raise PolicyError('policy must return a dictionary')
            return value
        except PolicyError: raise
        except Exception as e: raise PolicyError(type(e).__name__+': '+str(e)) from e
        raise PolicyError('policy did not return an action')

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0: raise PolicyError('step limit')

    def charge_value(self,value,multiplier=1):
        pending=[value]
        while pending:
            item=pending.pop()
            self.remaining-=multiplier*(len(item) if isinstance(item,str) else 1)
            if self.remaining<0:raise PolicyError('weighted work limit')
            if isinstance(item,dict):pending.extend(item.keys());pending.extend(item.values())
            elif isinstance(item,(tuple,list)):pending.extend(item)

    def assign(self, target, value, env):
        self.tick(); bounded(value)
        if isinstance(target, ast.Name):
            if target.id in self.calls or target.id=='obs': raise PolicyError('reserved assignment')
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if len(target.elts)!=len(value): raise PolicyError('unpack length')
            for t,v in zip(target.elts,value): self.assign(t,v,env)
        elif isinstance(target, ast.Subscript):
            container=self.expr(target.value,env);key=self.expr(target.slice,env)
            container[key]=value;bounded(container)
        else: raise PolicyError('unsupported assignment')

    def block(self, nodes, env):
        for n in nodes:
            self.tick()
            if isinstance(n, ast.Return): raise _Return(self.expr(n.value,env) if n.value else None)
            elif isinstance(n, ast.Assign):
                value=self.expr(n.value,env)
                for target in n.targets:self.assign(target,value,env)
            elif isinstance(n, ast.AugAssign):self.assign(n.target,self.binary(n.op,self.expr(n.target,env),self.expr(n.value,env)),env)
            elif isinstance(n, ast.If):self.block(n.body if self.expr(n.test,env) else n.orelse,env)
            elif isinstance(n, ast.For):
                iterable=self.expr(n.iter,env)
                if len(iterable)>1000:raise PolicyError('loop bound')
                for item in iterable:
                    self.tick();self.assign(n.target,item,env)
                    try:self.block(n.body,env)
                    except _Continue:continue
                    except _Break:break
                else:self.block(n.orelse,env)
            elif isinstance(n, ast.While):
                iterations=0
                broken=False
                while self.expr(n.test,env):
                    iterations+=1
                    if iterations>1000:raise PolicyError('loop bound')
                    try:self.block(n.body,env)
                    except _Continue:continue
                    except _Break:
                        broken=True
                        break
                if not broken:self.block(n.orelse,env)
            elif isinstance(n, ast.Break):raise _Break()
            elif isinstance(n, ast.Continue):raise _Continue()
            elif isinstance(n, ast.Expr):self.expr(n.value,env)
            elif not isinstance(n, ast.Pass):raise PolicyError('unsupported statement')

    def binary(self, op, a, b):
        if not isinstance(op,(ast.Add,ast.Mult)) and (type(a) not in (int,float) or type(b) not in (int,float)):
            raise PolicyError('numeric operands required')
        if isinstance(op, ast.Mult):
            for seq,count in ((a,b),(b,a)):
                if isinstance(seq,(list,tuple,str)) and type(count) is int and len(seq)*max(0,count)>4096:
                    raise PolicyError('repetition limit')
        if isinstance(op,ast.Add):v=a+b
        elif isinstance(op,ast.Sub):v=a-b
        elif isinstance(op,ast.Mult):v=a*b
        elif isinstance(op,ast.Div):v=a/b
        elif isinstance(op,ast.FloorDiv):v=a//b
        elif isinstance(op,ast.Mod):v=a%b
        else:raise PolicyError('unsupported operator')
        return bounded(v)

    def expr(self,n,env):
        value=self._expr(n,env)
        if isinstance(n,(ast.List,ast.Tuple,ast.Dict,ast.ListComp,ast.BinOp)):
            self.charge_value(value)
        return value

    def _expr(self, n, env):
        self.tick()
        if isinstance(n,ast.Constant):return n.value
        if isinstance(n,ast.Name):return env[n.id]
        if isinstance(n,(ast.List,ast.Tuple)):
            result=[self.expr(x,env) for x in n.elts]
            return bounded(tuple(result) if isinstance(n,ast.Tuple) else result)
        if isinstance(n,ast.Dict):return bounded({self.expr(k,env):self.expr(v,env) for k,v in zip(n.keys,n.values)})
        if isinstance(n,ast.Subscript):return self.expr(n.value,env)[self.expr(n.slice,env)]
        if isinstance(n,ast.Slice):return slice(*(self.expr(x,env) if x else None for x in (n.lower,n.upper,n.step)))
        if isinstance(n,ast.BinOp):return self.binary(n.op,self.expr(n.left,env),self.expr(n.right,env))
        if isinstance(n,ast.UnaryOp):
            v=self.expr(n.operand,env)
            return bounded(-v if isinstance(n.op,ast.USub) else +v if isinstance(n.op,ast.UAdd) else not v)
        if isinstance(n,ast.IfExp):return self.expr(n.body if self.expr(n.test,env) else n.orelse,env)
        if isinstance(n,ast.BoolOp):
            for node in n.values:
                v=self.expr(node,env)
                if isinstance(n.op,ast.And) and not v or isinstance(n.op,ast.Or) and v:return v
            return v
        if isinstance(n,ast.Compare):
            a=self.expr(n.left,env)
            for op,node in zip(n.ops,n.comparators):
                b=self.expr(node,env)
                self.charge_value(a);self.charge_value(b)
                if isinstance(op,ast.Eq):ok=a==b
                elif isinstance(op,ast.NotEq):ok=a!=b
                elif isinstance(op,ast.Lt):ok=a<b
                elif isinstance(op,ast.LtE):ok=a<=b
                elif isinstance(op,ast.Gt):ok=a>b
                elif isinstance(op,ast.GtE):ok=a>=b
                elif isinstance(op,ast.In):ok=a in b
                elif isinstance(op,ast.NotIn):ok=a not in b
                elif isinstance(op,(ast.Is,ast.IsNot)):
                    if a is not None and b is not None:raise PolicyError('identity comparison supports None only')
                    ok=(a is b) if isinstance(op,ast.Is) else (a is not b)
                else:raise PolicyError('comparison')
                if not ok:return False
                a=b
            return True
        if isinstance(n,ast.Call):
            args=[self.expr(x,env) for x in n.args]
            if isinstance(n.func,ast.Attribute):
                receiver=self.expr(n.func.value,env)
                if n.func.attr=='get' and type(receiver) is dict and 1<=len(args)<=2:
                    return receiver.get(*args)
                if n.func.attr=='append' and type(receiver) is list and len(args)==1:
                    if len(receiver)>=4096:raise PolicyError('collection limit')
                    self.charge_value(args[0]);receiver.append(args[0]);bounded(receiver)
                    return None
                raise PolicyError('method receiver or arguments are invalid')
            name=n.func.id
            multiplier=max(1,int(math.ceil(math.log2(max(2,len(args[0])))))) if name=='sorted' and args else 1
            for arg in args:self.charge_value(arg,multiplier)
            if name=='range':
                r=range(*args)
                if len(r)>1000:raise PolicyError('range bound')
                return list(r)
            funcs={'len':len,'min':min,'max':max,'sum':sum,'abs':abs,'round':round,'sorted':sorted,'int':int,'float':float,'bool':bool,'list':list,'tuple':tuple}
            return bounded(funcs[name](*args))
        if isinstance(n,ast.ListComp):
            g=n.generators[0];seq=self.expr(g.iter,env)
            if len(seq)>1000:raise PolicyError('comprehension bound')
            local=dict(env);result=[]
            for x in seq:
                self.tick();self.assign(g.target,x,local)
                if all(self.expr(c,local) for c in g.ifs):result.append(self.expr(n.elt,local))
            return bounded(result)
        raise PolicyError('unsupported expression')
