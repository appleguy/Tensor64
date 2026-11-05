"""Host-only graph binding for the checked experimental fused normalizer.

The caller supplies a loaded library built from the candidate sources. This
does not define target arithmetic or make the surrounding graph complete.
"""
import ctypes as C
import struct


class Quant(C.Structure):
    _fields_ = [('act', C.POINTER(C.c_int16)), ('sums', C.POINTER(C.c_int32)),
                ('scale', C.c_float), ('cols', C.c_uint)]


def bind(library, gamma_bits):
    gamma_bits = tuple(gamma_bits)
    if not gamma_bits or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in gamma_bits):
        raise ValueError('invalid gamma bits')
    fn = library.t64_norm_quant
    fn.argtypes = [C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_uint,
                   C.POINTER(Quant), C.POINTER(C.c_float)]
    fn.restype = C.c_bool
    width = len(gamma_bits)
    gamma = (C.c_uint32 * width)(*gamma_bits)

    def final_norm(state, step, identity):
        if step is not None or identity is not None:
            raise ValueError('invalid final normalization boundary')
        rows = state['hidden_bits']
        if not rows or any(len(row) != width or any(type(v) is not int or not 0 <= v <= 0xffffffff for v in row) for row in rows):
            raise ValueError('invalid hidden bits')
        result = []
        for row in rows:
            x = (C.c_uint32 * width)(*row)
            y = (C.c_float * width)()
            codes = (C.c_int16 * (((width + 63) // 64) * 64))()
            sums = (C.c_int32 * ((width + 63) // 64))()
            q = Quant(codes, sums, 0, 0)
            if not fn(C.cast(x, C.POINTER(C.c_float)), C.cast(gamma, C.POINTER(C.c_float)),
                      width, C.byref(q), y):
                raise ValueError('normalization rejected input')
            result.append(list(struct.unpack('=' + 'I' * width, bytes(y))))
        return {**state, 'hidden_bits': result}
    return final_norm
