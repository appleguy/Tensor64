# b-ecz.3 INT3 representability census

Build: `t64rom1:x5v6g5l2realmoe10f57644cce525f981d42982` at `/Volumes/NVM/Tensor64-Private/working/b-ecz4/build_fast_round_poll/g5l2`; export: `/Volumes/NVM/Tensor64-Private/working/b-ecz4/export`.
Source manifest SHA-256: `99218f8f1fdadcb8fbcc0f1b83da6f34e26677acd08616e0e3c6556913f424a1`; build manifest SHA-256: `6938060ab31c53a5fa86be4eddbfff3db53e6409622d7d96c5237d6972e07dbf`.

## Read accounting

The guest loads each of 10 shared layer records once per token and one top-1 expert record per layer; the second loop reuses the loaded layer. Per-layer PI payload is 980,416 B shared + 495,360 B selected expert = 1,475,776 B. Across 10 layers this is exactly 14,757,760 B/token. Shared matrix bytes below include codes+Q0.15 scales; expert-family rows represent one selected ID slice, while the accompanying slice table records all 10 possible experts. The remaining payload is norm/step float data and alignment.

Exact subset: `0` B/token saved (0.000000% of PI); exact shared matrices: `0` B/token; fully exact routed families: `0` B/token; upper bound including partial exact expert slices: `0` B/token (0.000000%).
Scanned 117,555,200 INT4 values; 8,602,130 (7.3175%) are outside [-4,3]. Fully representable shared matrices: 0; expert slices: 0.

## Streamed INT4 tensors

| Tensor / routed family | Shape | Reads/token | Bytes/read (codes+scales) | Bytes/token | Out of INT3 | Outside % | Exact INT3? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `blocks.0.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 19,222/327,680 | 5.8661% | no |
| `blocks.0.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 3,028/81,920 | 3.6963% | no |
| `blocks.0.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 6,099/81,920 | 7.4451% | no |
| `blocks.0.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 20,671/327,680 | 6.3083% | no |
| `blocks.0.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,383/368,640 | 7.1568% | no |
| `blocks.0.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,254/368,640 | 7.1219% | no |
| `blocks.0.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 23,772/368,640 | 6.4486% | no |
| `blocks.0.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 233,217/3,276,800 | 7.1172% | no |
| `blocks.0.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 235,252/3,276,800 | 7.1793% | no |
| `blocks.0.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 240,534/3,276,800 | 7.3405% | no |
| `blocks.1.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 21,009/327,680 | 6.4114% | no |
| `blocks.1.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,292/81,920 | 6.4600% | no |
| `blocks.1.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,374/81,920 | 6.5601% | no |
| `blocks.1.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 22,256/327,680 | 6.7920% | no |
| `blocks.1.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 22,809/368,640 | 6.1873% | no |
| `blocks.1.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 25,657/368,640 | 6.9599% | no |
| `blocks.1.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 25,891/368,640 | 7.0234% | no |
| `blocks.1.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 236,638/3,276,800 | 7.2216% | no |
| `blocks.1.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 241,821/3,276,800 | 7.3798% | no |
| `blocks.1.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 242,521/3,276,800 | 7.4012% | no |
| `blocks.2.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 21,767/327,680 | 6.6428% | no |
| `blocks.2.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 4,864/81,920 | 5.9375% | no |
| `blocks.2.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,967/81,920 | 7.2839% | no |
| `blocks.2.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 24,427/327,680 | 7.4545% | no |
| `blocks.2.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 25,087/368,640 | 6.8053% | no |
| `blocks.2.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,535/368,640 | 7.1981% | no |
| `blocks.2.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 27,153/368,640 | 7.3657% | no |
| `blocks.2.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 240,108/3,276,800 | 7.3275% | no |
| `blocks.2.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 243,528/3,276,800 | 7.4319% | no |
| `blocks.2.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 246,372/3,276,800 | 7.5187% | no |
| `blocks.3.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 21,029/327,680 | 6.4175% | no |
| `blocks.3.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 4,680/81,920 | 5.7129% | no |
| `blocks.3.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,767/81,920 | 7.0398% | no |
| `blocks.3.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 23,285/327,680 | 7.1060% | no |
| `blocks.3.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,405/368,640 | 7.1628% | no |
| `blocks.3.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,790/368,640 | 7.2673% | no |
| `blocks.3.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 27,407/368,640 | 7.4346% | no |
| `blocks.3.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 242,119/3,276,800 | 7.3889% | no |
| `blocks.3.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 243,895/3,276,800 | 7.4431% | no |
| `blocks.3.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 246,335/3,276,800 | 7.5175% | no |
| `blocks.4.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 22,439/327,680 | 6.8478% | no |
| `blocks.4.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,237/81,920 | 6.3928% | no |
| `blocks.4.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,578/81,920 | 6.8091% | no |
| `blocks.4.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 23,311/327,680 | 7.1140% | no |
| `blocks.4.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 25,241/368,640 | 6.8471% | no |
| `blocks.4.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,077/368,640 | 7.0738% | no |
| `blocks.4.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 25,799/368,640 | 6.9984% | no |
| `blocks.4.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 240,990/3,276,800 | 7.3544% | no |
| `blocks.4.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 245,055/3,276,800 | 7.4785% | no |
| `blocks.4.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 245,403/3,276,800 | 7.4891% | no |
| `blocks.5.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 23,369/327,680 | 7.1317% | no |
| `blocks.5.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,354/81,920 | 6.5356% | no |
| `blocks.5.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 6,004/81,920 | 7.3291% | no |
| `blocks.5.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 23,301/327,680 | 7.1109% | no |
| `blocks.5.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,157/368,640 | 7.0955% | no |
| `blocks.5.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,780/368,640 | 7.2645% | no |
| `blocks.5.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 26,714/368,640 | 7.2466% | no |
| `blocks.5.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 236,556/3,276,800 | 7.2191% | no |
| `blocks.5.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 242,264/3,276,800 | 7.3933% | no |
| `blocks.5.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 245,204/3,276,800 | 7.4830% | no |
| `blocks.6.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 21,266/327,680 | 6.4899% | no |
| `blocks.6.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,090/81,920 | 6.2134% | no |
| `blocks.6.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,734/81,920 | 6.9995% | no |
| `blocks.6.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 23,545/327,680 | 7.1854% | no |
| `blocks.6.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 27,215/368,640 | 7.3825% | no |
| `blocks.6.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,535/368,640 | 7.1981% | no |
| `blocks.6.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 27,144/368,640 | 7.3633% | no |
| `blocks.6.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 243,232/3,276,800 | 7.4229% | no |
| `blocks.6.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 244,513/3,276,800 | 7.4619% | no |
| `blocks.6.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 244,295/3,276,800 | 7.4553% | no |
| `blocks.7.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 20,728/327,680 | 6.3257% | no |
| `blocks.7.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 4,962/81,920 | 6.0571% | no |
| `blocks.7.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 6,117/81,920 | 7.4670% | no |
| `blocks.7.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 22,321/327,680 | 6.8118% | no |
| `blocks.7.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 27,639/368,640 | 7.4976% | no |
| `blocks.7.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 27,340/368,640 | 7.4164% | no |
| `blocks.7.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 26,430/368,640 | 7.1696% | no |
| `blocks.7.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 244,372/3,276,800 | 7.4576% | no |
| `blocks.7.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 244,575/3,276,800 | 7.4638% | no |
| `blocks.7.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 245,524/3,276,800 | 7.4928% | no |
| `blocks.8.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 20,956/327,680 | 6.3953% | no |
| `blocks.8.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 4,947/81,920 | 6.0388% | no |
| `blocks.8.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,436/81,920 | 6.6357% | no |
| `blocks.8.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 23,615/327,680 | 7.2067% | no |
| `blocks.8.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,638/368,640 | 7.2260% | no |
| `blocks.8.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 27,424/368,640 | 7.4392% | no |
| `blocks.8.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 24,910/368,640 | 6.7573% | no |
| `blocks.8.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 245,016/3,276,800 | 7.4773% | no |
| `blocks.8.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 246,746/3,276,800 | 7.5301% | no |
| `blocks.8.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 242,278/3,276,800 | 7.3937% | no |
| `blocks.9.attn.q_proj.weight` | 512×640 | 1 | 165,120 | 165,120 | 21,644/327,680 | 6.6052% | no |
| `blocks.9.attn.k_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,571/81,920 | 6.8005% | no |
| `blocks.9.attn.v_proj.weight` | 128×640 | 1 | 41,280 | 41,280 | 5,824/81,920 | 7.1094% | no |
| `blocks.9.attn.o_proj.weight` | 640×512 | 1 | 165,120 | 165,120 | 19,244/327,680 | 5.8728% | no |
| `blocks.9.shared_ffn.gate_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 26,024/368,640 | 7.0595% | no |
| `blocks.9.shared_ffn.up_proj.weight` | 576×640 | 1 | 185,760 | 185,760 | 27,596/368,640 | 7.4859% | no |
| `blocks.9.shared_ffn.down_proj.weight` | 640×576 | 1 | 185,760 | 185,760 | 22,791/368,640 | 6.1825% | no |
| `blocks.9.experts.wg.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 242,347/3,276,800 | 7.3958% | no |
| `blocks.9.experts.wu.routed_id_family` | 10×512×640 | 1 | 165,120 | 165,120 | 243,101/3,276,800 | 7.4189% | no |
| `blocks.9.experts.wd.routed_id_family` | 10×640×512 | 1 | 165,120 | 165,120 | 237,392/3,276,800 | 7.2446% | no |

## Routed expert slices

Each slice is scanned independently; exactly one expert ID is read per layer and token. `reads/token` for an individual ID depends on the router's token histogram; family-level reads are exactly 1/layer/token.

| Tensor slice | Shape | Bytes/read | Out of INT3 | Outside % | Exact INT3? |
|---|---:|---:|---:|---:|:---:|
| `blocks.0.experts.0.wg` | 512×640 | 165,120 | 22,696/327,680 | 6.9263% | no |
| `blocks.0.experts.0.wu` | 512×640 | 165,120 | 22,377/327,680 | 6.8289% | no |
| `blocks.0.experts.0.wd` | 640×512 | 165,120 | 22,756/327,680 | 6.9446% | no |
| `blocks.0.experts.1.wg` | 512×640 | 165,120 | 22,549/327,680 | 6.8814% | no |
| `blocks.0.experts.1.wu` | 512×640 | 165,120 | 23,623/327,680 | 7.2092% | no |
| `blocks.0.experts.1.wd` | 640×512 | 165,120 | 24,699/327,680 | 7.5375% | no |
| `blocks.0.experts.2.wg` | 512×640 | 165,120 | 24,271/327,680 | 7.4069% | no |
| `blocks.0.experts.2.wu` | 512×640 | 165,120 | 24,436/327,680 | 7.4573% | no |
| `blocks.0.experts.2.wd` | 640×512 | 165,120 | 23,076/327,680 | 7.0422% | no |
| `blocks.0.experts.3.wg` | 512×640 | 165,120 | 23,679/327,680 | 7.2263% | no |
| `blocks.0.experts.3.wu` | 512×640 | 165,120 | 23,928/327,680 | 7.3022% | no |
| `blocks.0.experts.3.wd` | 640×512 | 165,120 | 24,203/327,680 | 7.3862% | no |
| `blocks.0.experts.4.wg` | 512×640 | 165,120 | 23,379/327,680 | 7.1347% | no |
| `blocks.0.experts.4.wu` | 512×640 | 165,120 | 23,011/327,680 | 7.0224% | no |
| `blocks.0.experts.4.wd` | 640×512 | 165,120 | 24,286/327,680 | 7.4115% | no |
| `blocks.0.experts.5.wg` | 512×640 | 165,120 | 24,683/327,680 | 7.5327% | no |
| `blocks.0.experts.5.wu` | 512×640 | 165,120 | 23,416/327,680 | 7.1460% | no |
| `blocks.0.experts.5.wd` | 640×512 | 165,120 | 24,614/327,680 | 7.5116% | no |
| `blocks.0.experts.6.wg` | 512×640 | 165,120 | 23,354/327,680 | 7.1271% | no |
| `blocks.0.experts.6.wu` | 512×640 | 165,120 | 24,589/327,680 | 7.5040% | no |
| `blocks.0.experts.6.wd` | 640×512 | 165,120 | 24,023/327,680 | 7.3312% | no |
| `blocks.0.experts.7.wg` | 512×640 | 165,120 | 22,819/327,680 | 6.9638% | no |
| `blocks.0.experts.7.wu` | 512×640 | 165,120 | 23,216/327,680 | 7.0850% | no |
| `blocks.0.experts.7.wd` | 640×512 | 165,120 | 23,401/327,680 | 7.1414% | no |
| `blocks.0.experts.8.wg` | 512×640 | 165,120 | 22,246/327,680 | 6.7889% | no |
| `blocks.0.experts.8.wu` | 512×640 | 165,120 | 23,026/327,680 | 7.0270% | no |
| `blocks.0.experts.8.wd` | 640×512 | 165,120 | 24,968/327,680 | 7.6196% | no |
| `blocks.0.experts.9.wg` | 512×640 | 165,120 | 23,541/327,680 | 7.1841% | no |
| `blocks.0.experts.9.wu` | 512×640 | 165,120 | 23,630/327,680 | 7.2113% | no |
| `blocks.0.experts.9.wd` | 640×512 | 165,120 | 24,508/327,680 | 7.4792% | no |
| `blocks.1.experts.0.wg` | 512×640 | 165,120 | 23,928/327,680 | 7.3022% | no |
| `blocks.1.experts.0.wu` | 512×640 | 165,120 | 24,334/327,680 | 7.4261% | no |
| `blocks.1.experts.0.wd` | 640×512 | 165,120 | 25,094/327,680 | 7.6581% | no |
| `blocks.1.experts.1.wg` | 512×640 | 165,120 | 24,295/327,680 | 7.4142% | no |
| `blocks.1.experts.1.wu` | 512×640 | 165,120 | 23,847/327,680 | 7.2775% | no |
| `blocks.1.experts.1.wd` | 640×512 | 165,120 | 24,936/327,680 | 7.6099% | no |
| `blocks.1.experts.2.wg` | 512×640 | 165,120 | 23,231/327,680 | 7.0895% | no |
| `blocks.1.experts.2.wu` | 512×640 | 165,120 | 23,676/327,680 | 7.2253% | no |
| `blocks.1.experts.2.wd` | 640×512 | 165,120 | 23,776/327,680 | 7.2559% | no |
| `blocks.1.experts.3.wg` | 512×640 | 165,120 | 23,125/327,680 | 7.0572% | no |
| `blocks.1.experts.3.wu` | 512×640 | 165,120 | 23,367/327,680 | 7.1310% | no |
| `blocks.1.experts.3.wd` | 640×512 | 165,120 | 23,921/327,680 | 7.3001% | no |
| `blocks.1.experts.4.wg` | 512×640 | 165,120 | 24,401/327,680 | 7.4466% | no |
| `blocks.1.experts.4.wu` | 512×640 | 165,120 | 24,622/327,680 | 7.5140% | no |
| `blocks.1.experts.4.wd` | 640×512 | 165,120 | 24,089/327,680 | 7.3514% | no |
| `blocks.1.experts.5.wg` | 512×640 | 165,120 | 23,662/327,680 | 7.2211% | no |
| `blocks.1.experts.5.wu` | 512×640 | 165,120 | 24,016/327,680 | 7.3291% | no |
| `blocks.1.experts.5.wd` | 640×512 | 165,120 | 23,970/327,680 | 7.3151% | no |
| `blocks.1.experts.6.wg` | 512×640 | 165,120 | 23,587/327,680 | 7.1982% | no |
| `blocks.1.experts.6.wu` | 512×640 | 165,120 | 24,629/327,680 | 7.5162% | no |
| `blocks.1.experts.6.wd` | 640×512 | 165,120 | 23,005/327,680 | 7.0206% | no |
| `blocks.1.experts.7.wg` | 512×640 | 165,120 | 23,189/327,680 | 7.0767% | no |
| `blocks.1.experts.7.wu` | 512×640 | 165,120 | 24,381/327,680 | 7.4405% | no |
| `blocks.1.experts.7.wd` | 640×512 | 165,120 | 24,365/327,680 | 7.4356% | no |
| `blocks.1.experts.8.wg` | 512×640 | 165,120 | 23,583/327,680 | 7.1970% | no |
| `blocks.1.experts.8.wu` | 512×640 | 165,120 | 24,215/327,680 | 7.3898% | no |
| `blocks.1.experts.8.wd` | 640×512 | 165,120 | 24,358/327,680 | 7.4335% | no |
| `blocks.1.experts.9.wg` | 512×640 | 165,120 | 23,637/327,680 | 7.2134% | no |
| `blocks.1.experts.9.wu` | 512×640 | 165,120 | 24,734/327,680 | 7.5482% | no |
| `blocks.1.experts.9.wd` | 640×512 | 165,120 | 25,007/327,680 | 7.6315% | no |
| `blocks.2.experts.0.wg` | 512×640 | 165,120 | 23,299/327,680 | 7.1103% | no |
| `blocks.2.experts.0.wu` | 512×640 | 165,120 | 24,595/327,680 | 7.5058% | no |
| `blocks.2.experts.0.wd` | 640×512 | 165,120 | 24,747/327,680 | 7.5522% | no |
| `blocks.2.experts.1.wg` | 512×640 | 165,120 | 24,676/327,680 | 7.5305% | no |
| `blocks.2.experts.1.wu` | 512×640 | 165,120 | 24,733/327,680 | 7.5479% | no |
| `blocks.2.experts.1.wd` | 640×512 | 165,120 | 25,229/327,680 | 7.6993% | no |
| `blocks.2.experts.2.wg` | 512×640 | 165,120 | 24,123/327,680 | 7.3618% | no |
| `blocks.2.experts.2.wu` | 512×640 | 165,120 | 25,210/327,680 | 7.6935% | no |
| `blocks.2.experts.2.wd` | 640×512 | 165,120 | 24,951/327,680 | 7.6144% | no |
| `blocks.2.experts.3.wg` | 512×640 | 165,120 | 23,689/327,680 | 7.2293% | no |
| `blocks.2.experts.3.wu` | 512×640 | 165,120 | 24,105/327,680 | 7.3563% | no |
| `blocks.2.experts.3.wd` | 640×512 | 165,120 | 24,507/327,680 | 7.4789% | no |
| `blocks.2.experts.4.wg` | 512×640 | 165,120 | 24,235/327,680 | 7.3959% | no |
| `blocks.2.experts.4.wu` | 512×640 | 165,120 | 24,038/327,680 | 7.3358% | no |
| `blocks.2.experts.4.wd` | 640×512 | 165,120 | 24,685/327,680 | 7.5333% | no |
| `blocks.2.experts.5.wg` | 512×640 | 165,120 | 23,283/327,680 | 7.1054% | no |
| `blocks.2.experts.5.wu` | 512×640 | 165,120 | 23,260/327,680 | 7.0984% | no |
| `blocks.2.experts.5.wd` | 640×512 | 165,120 | 22,645/327,680 | 6.9107% | no |
| `blocks.2.experts.6.wg` | 512×640 | 165,120 | 24,059/327,680 | 7.3422% | no |
| `blocks.2.experts.6.wu` | 512×640 | 165,120 | 24,007/327,680 | 7.3264% | no |
| `blocks.2.experts.6.wd` | 640×512 | 165,120 | 24,912/327,680 | 7.6025% | no |
| `blocks.2.experts.7.wg` | 512×640 | 165,120 | 24,064/327,680 | 7.3438% | no |
| `blocks.2.experts.7.wu` | 512×640 | 165,120 | 24,399/327,680 | 7.4460% | no |
| `blocks.2.experts.7.wd` | 640×512 | 165,120 | 25,054/327,680 | 7.6459% | no |
| `blocks.2.experts.8.wg` | 512×640 | 165,120 | 24,155/327,680 | 7.3715% | no |
| `blocks.2.experts.8.wu` | 512×640 | 165,120 | 24,631/327,680 | 7.5168% | no |
| `blocks.2.experts.8.wd` | 640×512 | 165,120 | 24,702/327,680 | 7.5385% | no |
| `blocks.2.experts.9.wg` | 512×640 | 165,120 | 24,525/327,680 | 7.4844% | no |
| `blocks.2.experts.9.wu` | 512×640 | 165,120 | 24,550/327,680 | 7.4921% | no |
| `blocks.2.experts.9.wd` | 640×512 | 165,120 | 24,940/327,680 | 7.6111% | no |
| `blocks.3.experts.0.wg` | 512×640 | 165,120 | 24,769/327,680 | 7.5589% | no |
| `blocks.3.experts.0.wu` | 512×640 | 165,120 | 24,179/327,680 | 7.3788% | no |
| `blocks.3.experts.0.wd` | 640×512 | 165,120 | 24,873/327,680 | 7.5906% | no |
| `blocks.3.experts.1.wg` | 512×640 | 165,120 | 24,540/327,680 | 7.4890% | no |
| `blocks.3.experts.1.wu` | 512×640 | 165,120 | 24,449/327,680 | 7.4612% | no |
| `blocks.3.experts.1.wd` | 640×512 | 165,120 | 25,401/327,680 | 7.7518% | no |
| `blocks.3.experts.2.wg` | 512×640 | 165,120 | 23,874/327,680 | 7.2858% | no |
| `blocks.3.experts.2.wu` | 512×640 | 165,120 | 24,085/327,680 | 7.3502% | no |
| `blocks.3.experts.2.wd` | 640×512 | 165,120 | 22,765/327,680 | 6.9473% | no |
| `blocks.3.experts.3.wg` | 512×640 | 165,120 | 24,283/327,680 | 7.4106% | no |
| `blocks.3.experts.3.wu` | 512×640 | 165,120 | 24,893/327,680 | 7.5967% | no |
| `blocks.3.experts.3.wd` | 640×512 | 165,120 | 24,806/327,680 | 7.5702% | no |
| `blocks.3.experts.4.wg` | 512×640 | 165,120 | 24,635/327,680 | 7.5180% | no |
| `blocks.3.experts.4.wu` | 512×640 | 165,120 | 24,486/327,680 | 7.4725% | no |
| `blocks.3.experts.4.wd` | 640×512 | 165,120 | 24,339/327,680 | 7.4277% | no |
| `blocks.3.experts.5.wg` | 512×640 | 165,120 | 23,237/327,680 | 7.0914% | no |
| `blocks.3.experts.5.wu` | 512×640 | 165,120 | 23,673/327,680 | 7.2244% | no |
| `blocks.3.experts.5.wd` | 640×512 | 165,120 | 24,072/327,680 | 7.3462% | no |
| `blocks.3.experts.6.wg` | 512×640 | 165,120 | 23,909/327,680 | 7.2964% | no |
| `blocks.3.experts.6.wu` | 512×640 | 165,120 | 24,541/327,680 | 7.4893% | no |
| `blocks.3.experts.6.wd` | 640×512 | 165,120 | 24,775/327,680 | 7.5607% | no |
| `blocks.3.experts.7.wg` | 512×640 | 165,120 | 24,287/327,680 | 7.4118% | no |
| `blocks.3.experts.7.wu` | 512×640 | 165,120 | 24,223/327,680 | 7.3923% | no |
| `blocks.3.experts.7.wd` | 640×512 | 165,120 | 24,870/327,680 | 7.5897% | no |
| `blocks.3.experts.8.wg` | 512×640 | 165,120 | 24,106/327,680 | 7.3566% | no |
| `blocks.3.experts.8.wu` | 512×640 | 165,120 | 24,822/327,680 | 7.5751% | no |
| `blocks.3.experts.8.wd` | 640×512 | 165,120 | 25,003/327,680 | 7.6303% | no |
| `blocks.3.experts.9.wg` | 512×640 | 165,120 | 24,479/327,680 | 7.4704% | no |
| `blocks.3.experts.9.wu` | 512×640 | 165,120 | 24,544/327,680 | 7.4902% | no |
| `blocks.3.experts.9.wd` | 640×512 | 165,120 | 25,431/327,680 | 7.7609% | no |
| `blocks.4.experts.0.wg` | 512×640 | 165,120 | 24,397/327,680 | 7.4454% | no |
| `blocks.4.experts.0.wu` | 512×640 | 165,120 | 24,736/327,680 | 7.5488% | no |
| `blocks.4.experts.0.wd` | 640×512 | 165,120 | 25,455/327,680 | 7.7682% | no |
| `blocks.4.experts.1.wg` | 512×640 | 165,120 | 24,539/327,680 | 7.4887% | no |
| `blocks.4.experts.1.wu` | 512×640 | 165,120 | 24,374/327,680 | 7.4384% | no |
| `blocks.4.experts.1.wd` | 640×512 | 165,120 | 24,607/327,680 | 7.5095% | no |
| `blocks.4.experts.2.wg` | 512×640 | 165,120 | 24,405/327,680 | 7.4478% | no |
| `blocks.4.experts.2.wu` | 512×640 | 165,120 | 24,925/327,680 | 7.6065% | no |
| `blocks.4.experts.2.wd` | 640×512 | 165,120 | 24,443/327,680 | 7.4594% | no |
| `blocks.4.experts.3.wg` | 512×640 | 165,120 | 23,711/327,680 | 7.2360% | no |
| `blocks.4.experts.3.wu` | 512×640 | 165,120 | 24,314/327,680 | 7.4200% | no |
| `blocks.4.experts.3.wd` | 640×512 | 165,120 | 23,551/327,680 | 7.1872% | no |
| `blocks.4.experts.4.wg` | 512×640 | 165,120 | 24,492/327,680 | 7.4744% | no |
| `blocks.4.experts.4.wu` | 512×640 | 165,120 | 24,816/327,680 | 7.5732% | no |
| `blocks.4.experts.4.wd` | 640×512 | 165,120 | 25,344/327,680 | 7.7344% | no |
| `blocks.4.experts.5.wg` | 512×640 | 165,120 | 23,720/327,680 | 7.2388% | no |
| `blocks.4.experts.5.wu` | 512×640 | 165,120 | 24,492/327,680 | 7.4744% | no |
| `blocks.4.experts.5.wd` | 640×512 | 165,120 | 21,854/327,680 | 6.6693% | no |
| `blocks.4.experts.6.wg` | 512×640 | 165,120 | 23,321/327,680 | 7.1170% | no |
| `blocks.4.experts.6.wu` | 512×640 | 165,120 | 23,561/327,680 | 7.1902% | no |
| `blocks.4.experts.6.wd` | 640×512 | 165,120 | 25,030/327,680 | 7.6385% | no |
| `blocks.4.experts.7.wg` | 512×640 | 165,120 | 23,548/327,680 | 7.1863% | no |
| `blocks.4.experts.7.wu` | 512×640 | 165,120 | 24,958/327,680 | 7.6166% | no |
| `blocks.4.experts.7.wd` | 640×512 | 165,120 | 25,207/327,680 | 7.6926% | no |
| `blocks.4.experts.8.wg` | 512×640 | 165,120 | 24,998/327,680 | 7.6288% | no |
| `blocks.4.experts.8.wu` | 512×640 | 165,120 | 24,591/327,680 | 7.5046% | no |
| `blocks.4.experts.8.wd` | 640×512 | 165,120 | 24,973/327,680 | 7.6212% | no |
| `blocks.4.experts.9.wg` | 512×640 | 165,120 | 23,859/327,680 | 7.2812% | no |
| `blocks.4.experts.9.wu` | 512×640 | 165,120 | 24,288/327,680 | 7.4121% | no |
| `blocks.4.experts.9.wd` | 640×512 | 165,120 | 24,939/327,680 | 7.6108% | no |
| `blocks.5.experts.0.wg` | 512×640 | 165,120 | 24,034/327,680 | 7.3346% | no |
| `blocks.5.experts.0.wu` | 512×640 | 165,120 | 24,454/327,680 | 7.4628% | no |
| `blocks.5.experts.0.wd` | 640×512 | 165,120 | 24,943/327,680 | 7.6120% | no |
| `blocks.5.experts.1.wg` | 512×640 | 165,120 | 24,057/327,680 | 7.3416% | no |
| `blocks.5.experts.1.wu` | 512×640 | 165,120 | 24,128/327,680 | 7.3633% | no |
| `blocks.5.experts.1.wd` | 640×512 | 165,120 | 25,165/327,680 | 7.6797% | no |
| `blocks.5.experts.2.wg` | 512×640 | 165,120 | 23,671/327,680 | 7.2238% | no |
| `blocks.5.experts.2.wu` | 512×640 | 165,120 | 24,163/327,680 | 7.3740% | no |
| `blocks.5.experts.2.wd` | 640×512 | 165,120 | 23,766/327,680 | 7.2528% | no |
| `blocks.5.experts.3.wg` | 512×640 | 165,120 | 21,716/327,680 | 6.6272% | no |
| `blocks.5.experts.3.wu` | 512×640 | 165,120 | 23,833/327,680 | 7.2733% | no |
| `blocks.5.experts.3.wd` | 640×512 | 165,120 | 24,514/327,680 | 7.4811% | no |
| `blocks.5.experts.4.wg` | 512×640 | 165,120 | 24,174/327,680 | 7.3773% | no |
| `blocks.5.experts.4.wu` | 512×640 | 165,120 | 24,678/327,680 | 7.5311% | no |
| `blocks.5.experts.4.wd` | 640×512 | 165,120 | 22,927/327,680 | 6.9968% | no |
| `blocks.5.experts.5.wg` | 512×640 | 165,120 | 23,687/327,680 | 7.2287% | no |
| `blocks.5.experts.5.wu` | 512×640 | 165,120 | 24,561/327,680 | 7.4954% | no |
| `blocks.5.experts.5.wd` | 640×512 | 165,120 | 25,379/327,680 | 7.7451% | no |
| `blocks.5.experts.6.wg` | 512×640 | 165,120 | 23,202/327,680 | 7.0807% | no |
| `blocks.5.experts.6.wu` | 512×640 | 165,120 | 24,489/327,680 | 7.4734% | no |
| `blocks.5.experts.6.wd` | 640×512 | 165,120 | 24,672/327,680 | 7.5293% | no |
| `blocks.5.experts.7.wg` | 512×640 | 165,120 | 23,766/327,680 | 7.2528% | no |
| `blocks.5.experts.7.wu` | 512×640 | 165,120 | 22,990/327,680 | 7.0160% | no |
| `blocks.5.experts.7.wd` | 640×512 | 165,120 | 24,537/327,680 | 7.4881% | no |
| `blocks.5.experts.8.wg` | 512×640 | 165,120 | 24,124/327,680 | 7.3621% | no |
| `blocks.5.experts.8.wu` | 512×640 | 165,120 | 24,637/327,680 | 7.5186% | no |
| `blocks.5.experts.8.wd` | 640×512 | 165,120 | 24,700/327,680 | 7.5378% | no |
| `blocks.5.experts.9.wg` | 512×640 | 165,120 | 24,125/327,680 | 7.3624% | no |
| `blocks.5.experts.9.wu` | 512×640 | 165,120 | 24,331/327,680 | 7.4252% | no |
| `blocks.5.experts.9.wd` | 640×512 | 165,120 | 24,601/327,680 | 7.5076% | no |
| `blocks.6.experts.0.wg` | 512×640 | 165,120 | 24,479/327,680 | 7.4704% | no |
| `blocks.6.experts.0.wu` | 512×640 | 165,120 | 24,563/327,680 | 7.4960% | no |
| `blocks.6.experts.0.wd` | 640×512 | 165,120 | 24,723/327,680 | 7.5449% | no |
| `blocks.6.experts.1.wg` | 512×640 | 165,120 | 24,195/327,680 | 7.3837% | no |
| `blocks.6.experts.1.wu` | 512×640 | 165,120 | 24,683/327,680 | 7.5327% | no |
| `blocks.6.experts.1.wd` | 640×512 | 165,120 | 23,599/327,680 | 7.2018% | no |
| `blocks.6.experts.2.wg` | 512×640 | 165,120 | 24,927/327,680 | 7.6071% | no |
| `blocks.6.experts.2.wu` | 512×640 | 165,120 | 24,638/327,680 | 7.5189% | no |
| `blocks.6.experts.2.wd` | 640×512 | 165,120 | 23,959/327,680 | 7.3117% | no |
| `blocks.6.experts.3.wg` | 512×640 | 165,120 | 23,882/327,680 | 7.2882% | no |
| `blocks.6.experts.3.wu` | 512×640 | 165,120 | 24,520/327,680 | 7.4829% | no |
| `blocks.6.experts.3.wd` | 640×512 | 165,120 | 24,089/327,680 | 7.3514% | no |
| `blocks.6.experts.4.wg` | 512×640 | 165,120 | 24,329/327,680 | 7.4246% | no |
| `blocks.6.experts.4.wu` | 512×640 | 165,120 | 24,329/327,680 | 7.4246% | no |
| `blocks.6.experts.4.wd` | 640×512 | 165,120 | 24,974/327,680 | 7.6215% | no |
| `blocks.6.experts.5.wg` | 512×640 | 165,120 | 24,351/327,680 | 7.4313% | no |
| `blocks.6.experts.5.wu` | 512×640 | 165,120 | 24,473/327,680 | 7.4686% | no |
| `blocks.6.experts.5.wd` | 640×512 | 165,120 | 24,176/327,680 | 7.3779% | no |
| `blocks.6.experts.6.wg` | 512×640 | 165,120 | 23,743/327,680 | 7.2458% | no |
| `blocks.6.experts.6.wu` | 512×640 | 165,120 | 24,614/327,680 | 7.5116% | no |
| `blocks.6.experts.6.wd` | 640×512 | 165,120 | 24,707/327,680 | 7.5400% | no |
| `blocks.6.experts.7.wg` | 512×640 | 165,120 | 24,765/327,680 | 7.5577% | no |
| `blocks.6.experts.7.wu` | 512×640 | 165,120 | 24,409/327,680 | 7.4490% | no |
| `blocks.6.experts.7.wd` | 640×512 | 165,120 | 25,018/327,680 | 7.6349% | no |
| `blocks.6.experts.8.wg` | 512×640 | 165,120 | 24,458/327,680 | 7.4640% | no |
| `blocks.6.experts.8.wu` | 512×640 | 165,120 | 24,230/327,680 | 7.3944% | no |
| `blocks.6.experts.8.wd` | 640×512 | 165,120 | 24,217/327,680 | 7.3904% | no |
| `blocks.6.experts.9.wg` | 512×640 | 165,120 | 24,103/327,680 | 7.3557% | no |
| `blocks.6.experts.9.wu` | 512×640 | 165,120 | 24,054/327,680 | 7.3407% | no |
| `blocks.6.experts.9.wd` | 640×512 | 165,120 | 24,833/327,680 | 7.5784% | no |
| `blocks.7.experts.0.wg` | 512×640 | 165,120 | 24,106/327,680 | 7.3566% | no |
| `blocks.7.experts.0.wu` | 512×640 | 165,120 | 23,921/327,680 | 7.3001% | no |
| `blocks.7.experts.0.wd` | 640×512 | 165,120 | 24,371/327,680 | 7.4374% | no |
| `blocks.7.experts.1.wg` | 512×640 | 165,120 | 24,519/327,680 | 7.4826% | no |
| `blocks.7.experts.1.wu` | 512×640 | 165,120 | 24,176/327,680 | 7.3779% | no |
| `blocks.7.experts.1.wd` | 640×512 | 165,120 | 24,782/327,680 | 7.5629% | no |
| `blocks.7.experts.2.wg` | 512×640 | 165,120 | 24,687/327,680 | 7.5339% | no |
| `blocks.7.experts.2.wu` | 512×640 | 165,120 | 24,376/327,680 | 7.4390% | no |
| `blocks.7.experts.2.wd` | 640×512 | 165,120 | 24,793/327,680 | 7.5662% | no |
| `blocks.7.experts.3.wg` | 512×640 | 165,120 | 24,251/327,680 | 7.4008% | no |
| `blocks.7.experts.3.wu` | 512×640 | 165,120 | 24,482/327,680 | 7.4713% | no |
| `blocks.7.experts.3.wd` | 640×512 | 165,120 | 23,390/327,680 | 7.1381% | no |
| `blocks.7.experts.4.wg` | 512×640 | 165,120 | 24,147/327,680 | 7.3691% | no |
| `blocks.7.experts.4.wu` | 512×640 | 165,120 | 24,407/327,680 | 7.4484% | no |
| `blocks.7.experts.4.wd` | 640×512 | 165,120 | 24,747/327,680 | 7.5522% | no |
| `blocks.7.experts.5.wg` | 512×640 | 165,120 | 24,630/327,680 | 7.5165% | no |
| `blocks.7.experts.5.wu` | 512×640 | 165,120 | 24,395/327,680 | 7.4448% | no |
| `blocks.7.experts.5.wd` | 640×512 | 165,120 | 24,084/327,680 | 7.3499% | no |
| `blocks.7.experts.6.wg` | 512×640 | 165,120 | 25,016/327,680 | 7.6343% | no |
| `blocks.7.experts.6.wu` | 512×640 | 165,120 | 24,836/327,680 | 7.5793% | no |
| `blocks.7.experts.6.wd` | 640×512 | 165,120 | 24,883/327,680 | 7.5937% | no |
| `blocks.7.experts.7.wg` | 512×640 | 165,120 | 24,798/327,680 | 7.5677% | no |
| `blocks.7.experts.7.wu` | 512×640 | 165,120 | 24,644/327,680 | 7.5208% | no |
| `blocks.7.experts.7.wd` | 640×512 | 165,120 | 25,183/327,680 | 7.6852% | no |
| `blocks.7.experts.8.wg` | 512×640 | 165,120 | 24,198/327,680 | 7.3846% | no |
| `blocks.7.experts.8.wu` | 512×640 | 165,120 | 24,924/327,680 | 7.6062% | no |
| `blocks.7.experts.8.wd` | 640×512 | 165,120 | 24,466/327,680 | 7.4664% | no |
| `blocks.7.experts.9.wg` | 512×640 | 165,120 | 24,020/327,680 | 7.3303% | no |
| `blocks.7.experts.9.wu` | 512×640 | 165,120 | 24,414/327,680 | 7.4506% | no |
| `blocks.7.experts.9.wd` | 640×512 | 165,120 | 24,825/327,680 | 7.5760% | no |
| `blocks.8.experts.0.wg` | 512×640 | 165,120 | 24,185/327,680 | 7.3807% | no |
| `blocks.8.experts.0.wu` | 512×640 | 165,120 | 24,027/327,680 | 7.3325% | no |
| `blocks.8.experts.0.wd` | 640×512 | 165,120 | 22,839/327,680 | 6.9699% | no |
| `blocks.8.experts.1.wg` | 512×640 | 165,120 | 24,407/327,680 | 7.4484% | no |
| `blocks.8.experts.1.wu` | 512×640 | 165,120 | 24,941/327,680 | 7.6114% | no |
| `blocks.8.experts.1.wd` | 640×512 | 165,120 | 24,783/327,680 | 7.5632% | no |
| `blocks.8.experts.2.wg` | 512×640 | 165,120 | 24,419/327,680 | 7.4521% | no |
| `blocks.8.experts.2.wu` | 512×640 | 165,120 | 24,433/327,680 | 7.4564% | no |
| `blocks.8.experts.2.wd` | 640×512 | 165,120 | 24,343/327,680 | 7.4289% | no |
| `blocks.8.experts.3.wg` | 512×640 | 165,120 | 24,090/327,680 | 7.3517% | no |
| `blocks.8.experts.3.wu` | 512×640 | 165,120 | 23,809/327,680 | 7.2659% | no |
| `blocks.8.experts.3.wd` | 640×512 | 165,120 | 24,368/327,680 | 7.4365% | no |
| `blocks.8.experts.4.wg` | 512×640 | 165,120 | 24,630/327,680 | 7.5165% | no |
| `blocks.8.experts.4.wu` | 512×640 | 165,120 | 25,226/327,680 | 7.6984% | no |
| `blocks.8.experts.4.wd` | 640×512 | 165,120 | 24,761/327,680 | 7.5565% | no |
| `blocks.8.experts.5.wg` | 512×640 | 165,120 | 24,324/327,680 | 7.4231% | no |
| `blocks.8.experts.5.wu` | 512×640 | 165,120 | 24,000/327,680 | 7.3242% | no |
| `blocks.8.experts.5.wd` | 640×512 | 165,120 | 24,692/327,680 | 7.5354% | no |
| `blocks.8.experts.6.wg` | 512×640 | 165,120 | 24,498/327,680 | 7.4762% | no |
| `blocks.8.experts.6.wu` | 512×640 | 165,120 | 25,485/327,680 | 7.7774% | no |
| `blocks.8.experts.6.wd` | 640×512 | 165,120 | 24,111/327,680 | 7.3581% | no |
| `blocks.8.experts.7.wg` | 512×640 | 165,120 | 25,073/327,680 | 7.6517% | no |
| `blocks.8.experts.7.wu` | 512×640 | 165,120 | 24,632/327,680 | 7.5171% | no |
| `blocks.8.experts.7.wd` | 640×512 | 165,120 | 24,226/327,680 | 7.3932% | no |
| `blocks.8.experts.8.wg` | 512×640 | 165,120 | 24,705/327,680 | 7.5394% | no |
| `blocks.8.experts.8.wu` | 512×640 | 165,120 | 24,589/327,680 | 7.5040% | no |
| `blocks.8.experts.8.wd` | 640×512 | 165,120 | 23,996/327,680 | 7.3230% | no |
| `blocks.8.experts.9.wg` | 512×640 | 165,120 | 24,685/327,680 | 7.5333% | no |
| `blocks.8.experts.9.wu` | 512×640 | 165,120 | 25,604/327,680 | 7.8137% | no |
| `blocks.8.experts.9.wd` | 640×512 | 165,120 | 24,159/327,680 | 7.3727% | no |
| `blocks.9.experts.0.wg` | 512×640 | 165,120 | 24,926/327,680 | 7.6068% | no |
| `blocks.9.experts.0.wu` | 512×640 | 165,120 | 24,936/327,680 | 7.6099% | no |
| `blocks.9.experts.0.wd` | 640×512 | 165,120 | 23,567/327,680 | 7.1921% | no |
| `blocks.9.experts.1.wg` | 512×640 | 165,120 | 24,431/327,680 | 7.4557% | no |
| `blocks.9.experts.1.wu` | 512×640 | 165,120 | 24,159/327,680 | 7.3727% | no |
| `blocks.9.experts.1.wd` | 640×512 | 165,120 | 23,377/327,680 | 7.1341% | no |
| `blocks.9.experts.2.wg` | 512×640 | 165,120 | 24,449/327,680 | 7.4612% | no |
| `blocks.9.experts.2.wu` | 512×640 | 165,120 | 24,677/327,680 | 7.5308% | no |
| `blocks.9.experts.2.wd` | 640×512 | 165,120 | 24,458/327,680 | 7.4640% | no |
| `blocks.9.experts.3.wg` | 512×640 | 165,120 | 24,350/327,680 | 7.4310% | no |
| `blocks.9.experts.3.wu` | 512×640 | 165,120 | 24,390/327,680 | 7.4432% | no |
| `blocks.9.experts.3.wd` | 640×512 | 165,120 | 23,520/327,680 | 7.1777% | no |
| `blocks.9.experts.4.wg` | 512×640 | 165,120 | 24,349/327,680 | 7.4307% | no |
| `blocks.9.experts.4.wu` | 512×640 | 165,120 | 24,308/327,680 | 7.4182% | no |
| `blocks.9.experts.4.wd` | 640×512 | 165,120 | 24,140/327,680 | 7.3669% | no |
| `blocks.9.experts.5.wg` | 512×640 | 165,120 | 21,151/327,680 | 6.4548% | no |
| `blocks.9.experts.5.wu` | 512×640 | 165,120 | 21,543/327,680 | 6.5744% | no |
| `blocks.9.experts.5.wd` | 640×512 | 165,120 | 21,009/327,680 | 6.4114% | no |
| `blocks.9.experts.6.wg` | 512×640 | 165,120 | 24,499/327,680 | 7.4765% | no |
| `blocks.9.experts.6.wu` | 512×640 | 165,120 | 24,668/327,680 | 7.5281% | no |
| `blocks.9.experts.6.wd` | 640×512 | 165,120 | 24,418/327,680 | 7.4518% | no |
| `blocks.9.experts.7.wg` | 512×640 | 165,120 | 24,628/327,680 | 7.5159% | no |
| `blocks.9.experts.7.wu` | 512×640 | 165,120 | 24,888/327,680 | 7.5952% | no |
| `blocks.9.experts.7.wd` | 640×512 | 165,120 | 24,523/327,680 | 7.4838% | no |
| `blocks.9.experts.8.wg` | 512×640 | 165,120 | 25,293/327,680 | 7.7188% | no |
| `blocks.9.experts.8.wu` | 512×640 | 165,120 | 25,037/327,680 | 7.6407% | no |
| `blocks.9.experts.8.wd` | 640×512 | 165,120 | 24,746/327,680 | 7.5519% | no |
| `blocks.9.experts.9.wg` | 512×640 | 165,120 | 24,271/327,680 | 7.4069% | no |
| `blocks.9.experts.9.wu` | 512×640 | 165,120 | 24,495/327,680 | 7.4753% | no |
| `blocks.9.experts.9.wd` | 640×512 | 165,120 | 23,634/327,680 | 7.2125% | no |

## Non-INT4 payload in each layer record

Norm and step vectors streamed: 102,400 B/token; record alignment/padding: 960 B/token. These bytes are not reducible by packing INT4 weights.

## Lossy clipping/requant sizing (not evaluated)

No matrix is fully representable as INT3, so exact packing saves 0 B/token. The following whole-matrix plans greedily minimize the number of source codes outside [-4,3] per PI byte saved, then hard-clip those codes; this is a clipping burden, not an accuracy estimate. A new expected-t75 and measured per-token ID/logit-CRC divergence require a separately built lossy candidate and 128-token host replay; neither was generated under the <1% stop rule.

- 10%: target 1,475,776 B/token; selected 47 matrices/families, savings 1,505,280 B/token (raw PI ceiling 77.33 ms/token); hard-clip at least 803,408/12,042,240 selected source values (6.6716%) outside INT3. Reachable by INT3 alone: yes; shortfall 0 B/token. Accuracy cost/token: not measured.
- 25%: target 3,689,440 B/token; selected 100 matrices/families, savings 3,635,200 B/token (raw PI ceiling 186.74 ms/token); hard-clip at least 8,602,130/117,555,200 selected source values (7.3175%) outside INT3. Reachable by INT3 alone: no; shortfall 54,240 B/token. Accuracy cost/token: not measured.

## Census outputs

Machine-readable details and build/export integrity checks: [`CENSUS.json`](CENSUS.json). PI service value is priced at 51.37 ms per decimal MB; no console, SC64, or card write was performed.
