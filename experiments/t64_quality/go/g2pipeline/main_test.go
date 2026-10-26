package main

import "testing"

func TestXXH64Vectors(t *testing.T) {
	for _, tc := range []struct { in string; want uint64 }{
		{"", 0xef46db3751d8e999},
		{"a", 0xd24ec4f1a98c6e5b},
		{"abc", 0x44bc2cf5ad770999},
	} { if got:=xxh64([]byte(tc.in)); got!=tc.want {t.Errorf("xxh64(%q)=%016x want %016x",tc.in,got,tc.want)} }
}
