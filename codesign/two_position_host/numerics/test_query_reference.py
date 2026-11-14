"""Small independent fixtures for packed codes, rounding and negative Q6 floor."""
import unittest
import numpy as np
import query_reference as q

class QueryReferenceTest(unittest.TestCase):
    def test_packed_row_column_nibbles_and_big_endian_scale(self):
        raw=bytearray(256)
        expected=np.empty((8,64),dtype=np.int16)
        for row in range(8):
            for col in range(64):
                code=(3*row+col)%16
                expected[row,col]=code-8
                offset=(col//4)*16+row*2
                word=(raw[offset]<<8)|raw[offset+1]
                word|=code<<(4*(col%4))
                raw[offset]=word>>8; raw[offset+1]=word&255
        weights,scale=q.decode_query(bytes(raw),bytes([0x12,0x34]),8,64)
        np.testing.assert_array_equal(weights,expected)
        np.testing.assert_array_equal(scale,[[0x1234]])

    def test_nearest_even_and_negative_floor_per_tile(self):
        x=np.zeros(64,dtype=np.float32)
        x[:6]=[8191,0.5,1.5,2.5,-0.5,-1.5]
        act,sums,scale=q.quantize(x)
        np.testing.assert_array_equal(act[:6],[8191,0,2,2,0,-2])
        self.assertEqual(float(scale),1.0)
        self.assertEqual(int(sums[0]),8193)
        weights=np.zeros((8,64),dtype=np.int16)
        weights[0,1]=-1; weights[1,1]=1
        input_codes=np.zeros(64,dtype=np.int16); input_codes[1]=1
        result,out=q.project(weights,np.array([[1]],dtype=np.int64),input_codes,np.float32(1))
        np.testing.assert_array_equal(result,[-1,0,0,0,0,0,0,0])
        self.assertEqual(float(out[0]),-1/64)
        weights=np.zeros((8,128),dtype=np.int16); weights[0,0]=weights[0,64]=-1
        input_codes=np.zeros(128,dtype=np.int16); input_codes[0]=input_codes[64]=1
        result,_=q.project(weights,np.array([[1,1]],dtype=np.int64),input_codes,np.float32(1))
        self.assertEqual(int(result[0]),-2)  # floor each negative tile before addition

    def test_rejects_bad_geometry_and_scale(self):
        with self.assertRaises(ValueError): q.decode_query(bytes(256),b'\x80\x00',8,64)
        with self.assertRaises(ValueError): q.quantize(np.zeros(63,np.float32))
        with self.assertRaises(ValueError): q.project(np.zeros((8,64),np.int16),np.zeros((2,1),np.int64),np.zeros(64,np.int16),np.float32(1))

if __name__=='__main__': unittest.main()
