"""Declarative N1 Functional graph authoring and strict, non-executing reader."""
from collections import namedtuple
import json
import threading

Call = namedtuple('Call', 'layer visit inputs outputs')
# experts, picks, expert width, always-on FFN width
GEOMETRY = {name: (256, 32, 64, 128) for name in ('ctrl', 'passbias', 'keep8')}
GEOMETRY.update(chat16=(128, 16, 128, 192), chat8=(64, 8, 256, 192))
_ARMS = tuple(GEOMETRY)


def model_name(arm):
    return f'N1_{GEOMETRY[arm][1]}x3_{arm}'


_BLOCK = None
_BLOCK_LOCK = threading.RLock()


def layer_type(stages=None):
    with _BLOCK_LOCK:
        return _layer_type(stages)


def _layer_type(stages=None):
    """Register the block; bound stages use site -1, 0..14 and 15."""
    import keras
    global _BLOCK
    if stages is not None:
        raise ValueError('bind stages using n1stack.bind.bind')
    if _BLOCK is not None:
        return _BLOCK
    @keras.saving.register_keras_serializable(package='N1Stack', name='N1Block')
    class N1Block(keras.layers.Layer):
        def __init__(self, role, width=512, experts=256, top_k=32, keep=0,
                     expert_width=64, shared_width=128, extra_read=False,
                     pass_bias=False, **kwargs):
            kwargs.pop('autocast', None)
            super().__init__(autocast=False, **kwargs)
            self.role = role
            self.geometry = dict(width=width, experts=experts, top_k=top_k, keep=keep,
                                 expert_width=expert_width, shared_width=shared_width,
                                 extra_read=extra_read, pass_bias=pass_bias)
            if role not in ('stem', *'ABCDE', 'head') or width != 512 or (experts, top_k, expert_width, shared_width) not in GEOMETRY.values() or keep not in (0, 8) or extra_read != (role == 'E') or not isinstance(pass_bias, bool):
                raise ValueError('unsupported N1 block geometry')
            object.__setattr__(self, '_stages', None)

        def bind_stages(self, stages):
            if self._stages is not None:
                raise RuntimeError('block already bound')
            object.__setattr__(self, '_stages', stages)

        def get_config(self):
            return {**super().get_config(), 'role': self.role, **self.geometry}

        def compute_output_spec(self, *xs, visit=None, **kwargs):
            tensor = keras.KerasTensor
            b, t = xs[0].shape[:2]
            h = tensor((b, t, 512), dtype='float32')
            if self.role == 'stem':
                return (h, tensor((None,), dtype='int64'), tensor((b, 1, t, t), dtype='bool'),
                        tensor((b, 1, t, 32), dtype='float32'), tensor((b, 1, t, 32), dtype='float32'))
            if self.role == 'head':
                return tensor((b, t, 2048), dtype='float32'), tensor((15, self.geometry['experts']), dtype='int64')
            result = (h, tensor((self.geometry['experts'],), dtype='int64'))
            if self.geometry['keep'] == 8 and visit == 0:
                result += (tensor((None, 8), dtype='int64'),)
            return result

        def call(self, *args, visit=None):
            if self._stages is None:
                raise RuntimeError('N1 blocks need bound stages')
            site = -1 if self.role == 'stem' else 15 if self.role == 'head' else visit * 5 + 'ABCDE'.index(self.role)
            return self._stages[site](*args)
    _BLOCK = N1Block
    return N1Block


def build(arm):
    import keras
    if arm not in _ARMS:
        raise ValueError('unknown N1 arm')
    n, k, hidden, shared = GEOMETRY[arm]
    def block(*args, **kwargs):
        return layer_type()(*args, experts=n, top_k=k, expert_width=hidden, shared_width=shared, **kwargs)

    xs = [keras.Input(shape=(None,), dtype='int64', name=s) for s in ('ids', 'segment', 'pos')]
    h, *side = block('stem', name='stem')(*xs)
    cores = [block(k, name='core_' + k, keep=8 if arm == 'keep8' else 0,
                   pass_bias=arm == 'passbias', extra_read=k == 'E') for k in 'ABCDE']
    loads, retained = [], {}
    for visit in range(3):
        for letter, core in zip('ABCDE', cores):
            args = (h, *side, retained[letter]) if arm == 'keep8' and visit else (h, *side)
            out = core(*args, visit=visit)
            h, counts = out[:2]
            if arm == 'keep8' and visit == 0:
                retained[letter] = out[2]
            loads.append(counts)
    y = block('head', name='head')(h, *side, *loads)
    return keras.Model(xs, y, name=model_name(arm))


def render(arm):
    return build(arm).to_json()


def _validated(raw):
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    def same(a, b):
        return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError('nonfinite JSON number: ' + value)
    try:
        data = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
        require(same({k:v for k,v in data.items() if k != 'config'}, {'module':'keras.src.models.functional', 'class_name':'Functional', 'registered_name':'Functional', 'build_config':{'input_shape':None}, 'compile_config':{}}), 'invalid model metadata')
        config = data['config']
        require(set(config) == {'name','trainable','layers','input_layers','output_layers'} and config['trainable'] is True, 'invalid model configuration')
        name = config['name']
        arm = name.rsplit('_', 1)[-1]
        require(arm in _ARMS and name == model_name(arm) and data['class_name'] == 'Functional', 'unsupported model')
        n, k, hidden, shared = GEOMETRY[arm]
        names = ['ids', 'segment', 'pos', 'stem', *('core_' + x for x in 'ABCDE'), 'head']
        ls = config['layers']
        require([x['name'] for x in ls] == names, 'invalid layers')
        layers = {x['name']: x for x in ls}
        for name in names[:3]:
            layer = layers[name]
            require(same({k:v for k,v in layer.items() if k != 'config'}, {'module':'keras.layers','class_name':'InputLayer','registered_name':None,'name':name,'inbound_nodes':[]}) and same(layer['config'], {'batch_shape':[None,None], 'dtype':'int64', 'sparse':False, 'ragged':False, 'name':name, 'optional':False}), 'invalid input')
        for name in names[3:]:
            layer = layers[name]
            role = name[5:] if name.startswith('core_') else name
            core = name.startswith('core_')
            expected = {'name':name, 'trainable':True, 'dtype':{'module':'keras','class_name':'DTypePolicy','config':{'name':'float32'},'registered_name':None}, 'role':role, 'width':512, 'experts':n, 'top_k':k, 'keep':8 if core and arm=='keep8' else 0, 'expert_width':hidden, 'shared_width':shared, 'extra_read':role=='E', 'pass_bias':core and arm=='passbias'}
            require(same({k:v for k,v in layer.items() if k not in ('config','inbound_nodes')}, {'module':'n1stack.graph','class_name':'N1Block','registered_name':'N1Stack>N1Block','build_config':{'input_shape':None},'name':name}) and same(layer['config'],expected), 'invalid block config')
            require(len(layer['inbound_nodes']) == (3 if core else 1), 'invalid call count')
        require(same(config['input_layers'], [[x,0,0] for x in names[:3]]) and same(config['output_layers'], [['head',0,0],['head',0,1]]), 'invalid endpoints')
        inputs = tuple(tuple(x) for x in config['input_layers'])
        require(inputs == tuple((x,0,0) for x in names[:3]), 'invalid inputs')
        ends = tuple(tuple(x) for x in config['output_layers'])
        done = set(inputs)
        active = set()
        calls = []
        def visit(ref):
            require(len(ref)==3 and type(ref[1]) is int and type(ref[2]) is int and ref[1]>=0 and ref[2]>=0, 'invalid reference')
            if ref in done:
                return
            name, index, slot = ref
            require(name in names[3:], 'unknown source')
            core = name.startswith('core_')
            count = 5 if name=='stem' else 3 if core and arm=='keep8' and index==0 else 2
            require(index < (3 if core else 1) and slot < count, 'invalid output')
            key = (name,index)
            require(key not in active, 'cyclic graph')
            active.add(key)
            node = layers[name]['inbound_nodes'][index]
            require(set(node) == {'args','kwargs'} and isinstance(node['args'],list) and same(node['kwargs'], ({'visit':index} if core else {})), 'invalid call arguments')
            parents = []
            for arg in node['args']:
                history = arg['config']['keras_history']
                parent = tuple(history)
                require(len(parent)==3, 'invalid tensor history')
                source, src_index, src_slot = parent
                if source in names[:3]:
                    shape, dtype = [None,None], 'int64'
                elif source=='stem':
                    require(type(src_slot) is int and 0<=src_slot<5, 'invalid stem slot')
                    shape, dtype = [([None,None,512],'float32'),([None],'int64'),([None,1,None,None],'bool'),([None,1,None,32],'float32'),([None,1,None,32],'float32')][src_slot]
                elif source in names[4:9]:
                    require(type(src_slot) is int and src_slot in (0,1,2), 'invalid core slot')
                    shape, dtype = [([None,None,512],'float32'),([n],'int64'),([None,8],'int64')][src_slot]
                else:
                    raise ValueError('invalid tensor source')
                require(same(arg, {'class_name':'__keras_tensor__','config':{'shape':shape,'dtype':dtype,'keras_history':history}}), 'invalid tensor metadata')
                visit(parent)
                parents.append(parent)
            active.remove(key)
            outputs = tuple((name,index,i) for i in range(count))
            done.update(outputs)
            calls.append(Call(name, index if core else None, tuple(parents), outputs))
        for end in ends:
            visit(end)
        require([(c.layer,c.visit) for c in calls] == [('stem',None), *[('core_'+r,v) for v in range(3) for r in 'ABCDE'], ('head',None)], 'invalid traversal')
        require(calls[0].inputs == inputs, 'invalid stem wiring')
        h, *side = calls[0].outputs
        loads, anchors = [], {}
        for call in calls[1:-1]:
            expected = (h,*side) + ((anchors[call.layer],) if arm=='keep8' and call.visit else ())
            require(call.inputs==expected, 'invalid core wiring or keep anchor')
            h = call.outputs[0]
            loads.append(call.outputs[1])
            if arm=='keep8' and call.visit==0:
                anchors[call.layer] = call.outputs[2]
        require(calls[-1].inputs == (h,*side,*loads) and calls[-1].outputs == ends, 'invalid head wiring')
        return arm, tuple(calls)
    except (TypeError, KeyError, IndexError, AttributeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('invalid N1 graph') from exc


def arm_of(raw):
    return _validated(raw)[0]


def read(raw):
    return _validated(raw)[1]
