package main

import (
	"encoding/json"
	"fmt"
	"math/big"
	"regexp"
)

// USD is integer microdollars. Provider decimals always round UP, never through float64.
type USD int64

const capUSD USD = 100_000_000
const alarmUSD USD = 80_000_000

var decimalUSD = regexp.MustCompile(`^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$`)

func money(s string) (USD, error) {
	if len(s) > 128 || !decimalUSD.MatchString(s) {
		return 0, fmt.Errorf("invalid nonnegative dollar amount")
	}
	r, ok := new(big.Rat).SetString(s)
	if !ok || r.Sign() < 0 || r.Cmp(big.NewRat(1_000_000, 1)) > 0 {
		return 0, fmt.Errorf("invalid nonnegative dollar amount")
	}
	r.Mul(r, big.NewRat(1_000_000, 1))
	n, rem := new(big.Int), new(big.Int)
	n.QuoRem(r.Num(), r.Denom(), rem)
	if rem.Sign() > 0 {
		n.Add(n, big.NewInt(1))
	}
	return USD(n.Int64()), nil
}
func (u USD) String() string               { return fmt.Sprintf("%d.%06d", u/1_000_000, u%1_000_000) }
func (u USD) MarshalJSON() ([]byte, error) { return json.Marshal(u.String()) }
func (u *USD) UnmarshalJSON(b []byte) error {
	var s string
	if len(b) > 0 && b[0] == '"' {
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
	} else {
		s = string(b)
	}
	v, err := money(s)
	*u = v
	return err
}
func prorate(rate USD, units, seconds, period int64) USD {
	return USD((int64(rate)*units*seconds + period - 1) / period)
}
