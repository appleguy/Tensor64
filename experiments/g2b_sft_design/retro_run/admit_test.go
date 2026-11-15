package main

import "testing"

func TestKeyNeed(t *testing.T) {
	for _, c := range []struct{ keys, min, want int }{{1, 3, 0}, {2, 3, 0}, {3, 3, 3}, {5, 3, 3}, {10, 3, 5}, {1, 1, 1}, {10, 1, 5}} {
		if got := keyNeed(c.keys, c.min); got != c.want {
			t.Errorf("keyNeed(%d,%d)=%d want %d", c.keys, c.min, got, c.want)
		}
	}
}

func TestDistinctIn(t *testing.T) {
	hs := []uint64{7, 8, 7, 9, 8, 7}
	if got := distinctIn(hs, []int{0, 1, 2, 3, 4, 5}, 0, 5); got != 3 {
		t.Errorf("all window: %d", got)
	}
	if got := distinctIn(hs, []int{0, 2, 5}, 0, 5); got != 1 {
		t.Errorf("one word repeated three times must count once: %d", got)
	}
	if got := distinctIn(hs, []int{1, 3}, 2, 5); got != 1 {
		t.Errorf("out-of-window position counted: %d", got)
	}
}
