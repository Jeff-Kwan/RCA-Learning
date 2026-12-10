from v9_py.src.representation import Application, Input, Value

def lower(c,task,node):
    op=node.op
    source=Input(task.input_type)
    if op=='input':
        return source
    if op=='const':
        return Value('int32',node.args[0])
    if op in ('read','sum_window'):
        name='seq16.'+op
        args=(source,*(Value('int32',i) for i in node.args))
    elif op=='shift':
        name='seq16.shift'
        args=(lower(c,task,node.args[0]),Value('int32',node.args[1]))
    else:
        name=({'sub_seq':'seq16.sub','add_seq':'seq16.add','absdiff_seq':'seq16.absdiff'} |
              {name:'int.'+name for name in ('add','sub','minimum','lt','select','absdiff')}).get(op,op)
        args=tuple(lower(c,task,child) for child in node.args)
    return Application(name,args,c.language.definition(name).output)
