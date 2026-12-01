# Pebble-25M W6 group64 packing contract

Pinned rev `9abce57d0017d9eb2f344579edf7bd09a61e6b0f`. Full group = 48 B (64 signed 6-bit codes). Derived from header shapes only;
totals asserted equal to the Web lane PI floor W6 scenario.

code 18,993,600 B | scales 791,400 B | tail pad 672,432 B (3.54% of codes)

| tensor | rows | K | groups | tail codes | code B | scale B | pad B |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blocks.0.mixer.in_proj.weight` | 2707 | 608 | 10 | 32 | 1,299,360 | 54,140 | 64,968 |
| `blocks.0.mixer.out_proj.weight` | 608 | 1216 | 19 | 0 | 554,496 | 23,104 | 0 |
| `blocks.1.mixer.in_proj.weight` | 2707 | 608 | 10 | 32 | 1,299,360 | 54,140 | 64,968 |
| `blocks.1.mixer.out_proj.weight` | 608 | 1216 | 19 | 0 | 554,496 | 23,104 | 0 |
| `blocks.2.mixer.in_proj.weight` | 2707 | 608 | 10 | 32 | 1,299,360 | 54,140 | 64,968 |
| `blocks.2.mixer.out_proj.weight` | 608 | 1216 | 19 | 0 | 554,496 | 23,104 | 0 |
| `blocks.3.fc1.weight` | 2432 | 608 | 10 | 32 | 1,167,360 | 48,640 | 58,368 |
| `blocks.3.fc2.weight` | 608 | 2432 | 38 | 0 | 1,108,992 | 46,208 | 0 |
| `blocks.3.wo.weight` | 608 | 608 | 10 | 32 | 291,840 | 12,160 | 14,592 |
| `blocks.3.wqkv.weight` | 1824 | 608 | 10 | 32 | 875,520 | 36,480 | 43,776 |
| `blocks.4.mixer.in_proj.weight` | 2707 | 608 | 10 | 32 | 1,299,360 | 54,140 | 64,968 |
| `blocks.4.mixer.out_proj.weight` | 608 | 1216 | 19 | 0 | 554,496 | 23,104 | 0 |
| `blocks.5.mixer.in_proj.weight` | 2707 | 608 | 10 | 32 | 1,299,360 | 54,140 | 64,968 |
| `blocks.5.mixer.out_proj.weight` | 608 | 1216 | 19 | 0 | 554,496 | 23,104 | 0 |
| `blocks.6.mixer.in_proj.weight` | 2707 | 608 | 10 | 32 | 1,299,360 | 54,140 | 64,968 |
| `blocks.6.mixer.out_proj.weight` | 608 | 1216 | 19 | 0 | 554,496 | 23,104 | 0 |
| `blocks.7.fc1.weight` | 2432 | 608 | 10 | 32 | 1,167,360 | 48,640 | 58,368 |
| `blocks.7.fc2.weight` | 608 | 2432 | 38 | 0 | 1,108,992 | 46,208 | 0 |
| `blocks.7.wo.weight` | 608 | 608 | 10 | 32 | 291,840 | 12,160 | 14,592 |
| `blocks.7.wqkv.weight` | 1824 | 608 | 10 | 32 | 875,520 | 36,480 | 43,776 |
| `wte.weight` | 2048 | 608 | 10 | 32 | 983,040 | 40,960 | 49,152 |

**K with a tail:** [608]
**K exact on 64:** [1216, 2432]

(13 of 21 matrices carry a tail.)
