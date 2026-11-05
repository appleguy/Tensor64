package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

type Audio struct {
	Rate    int
	Samples [][2]float32
}

func readWAV(path string) (Audio, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return Audio{}, e
	}
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return Audio{}, fmt.Errorf("expected RIFF WAVE: %s", path)
	}
	rate, bits, ch, format := 0, 0, 0, 0
	var data []byte
	for p := 12; p+8 <= len(b); {
		n := int(binary.LittleEndian.Uint32(b[p+4:]))
		p += 8
		if n > len(b)-p {
			return Audio{}, fmt.Errorf("truncated WAV chunk")
		}
		switch string(b[p-8 : p-4]) {
		case "fmt ":
			if n < 16 {
				return Audio{}, fmt.Errorf("short fmt")
			}
			format = int(binary.LittleEndian.Uint16(b[p:]))
			ch = int(binary.LittleEndian.Uint16(b[p+2:]))
			rate = int(binary.LittleEndian.Uint32(b[p+4:]))
			bits = int(binary.LittleEndian.Uint16(b[p+14:]))
		case "data":
			data = b[p : p+n]
		}
		p += n + n%2
	}
	if format != 1 || ch != 2 || (bits != 16 && bits != 24 && bits != 32) || rate < 8000 || rate > 192000 || len(data) == 0 || len(data)%(2*(bits/8)) != 0 {
		return Audio{}, fmt.Errorf("need stereo integer PCM16/24/32, 8–192 kHz; got format=%d ch=%d bits=%d rate=%d", format, ch, bits, rate)
	}
	a := Audio{Rate: rate, Samples: make([][2]float32, len(data)/(2*(bits/8)))}
	p := 0
	for i := range a.Samples {
		for c := 0; c < 2; c++ {
			var v int32
			switch bits {
			case 16:
				v = int32(int16(binary.LittleEndian.Uint16(data[p:])))
			case 24:
				v = int32(data[p]) | int32(data[p+1])<<8 | int32(data[p+2])<<16
				if v&0x800000 != 0 {
					v |= ^0xffffff
				}
			case 32:
				v = int32(binary.LittleEndian.Uint32(data[p:]))
			}
			a.Samples[i][c] = float32(float64(v) / math.Pow(2, float64(bits-1)))
			p += bits / 8
		}
	}
	return a, nil
}
func writeWAV(path string, a Audio) error {
	f, e := os.Create(path)
	if e != nil {
		return e
	}
	defer f.Close()
	n := len(a.Samples) * 4
	b := make([]byte, 44+n)
	copy(b, "RIFF")
	binary.LittleEndian.PutUint32(b[4:], uint32(36+n))
	copy(b[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(b[16:], 16)
	binary.LittleEndian.PutUint16(b[20:], 1)
	binary.LittleEndian.PutUint16(b[22:], 2)
	binary.LittleEndian.PutUint32(b[24:], uint32(a.Rate))
	binary.LittleEndian.PutUint32(b[28:], uint32(a.Rate*4))
	binary.LittleEndian.PutUint16(b[32:], 4)
	binary.LittleEndian.PutUint16(b[34:], 16)
	copy(b[36:], "data")
	binary.LittleEndian.PutUint32(b[40:], uint32(n))
	for i, s := range a.Samples {
		for c, v := range s {
			q := int16(math.Round(math.Max(-32768, math.Min(32767, float64(v)*32768))))
			binary.LittleEndian.PutUint16(b[44+i*4+c*2:], uint16(q))
		}
	}
	_, e = f.Write(b)
	return e
}
