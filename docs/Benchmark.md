# V5 Max Alpha · Performance and audio fidelity

**Built with Fish Audio** · 0.1.0-alpha.1 · 2026-12-29

[Project overview](../README.md) · [Measurement data and PCM hashes](benchmark-data.json) · [How to check your own runs](Architecture.md#how-to-compare)

The public Alpha generated **15.604 seconds of audio in 50.086 seconds** on a single RTX 3080 10 GB. An earlier local FP8 run generated the same samples in 401.585 seconds. Across these two recorded workflows, elapsed time fell **87.53%** and the speed ratio was **8.02×**.

![Local FP8 baseline and Alpha batch times on the same RTX 3080.](figures/speed.svg)

## Where the time went

| Line | Seed | Audio | Local FP8 | Alpha |
| --- | ---: | ---: | ---: | ---: |
| Mandarin A | 12345 | 3.390 s | 124.09 s | 14.54 s |
| Japanese | 42701 | 4.412 s | 114.92 s | 14.15 s |
| Mandarin B | 32198 | 7.802 s | 162.57 s | 21.33 s |
| **All three** | | **15.604 s** | **401.59 s** | **50.09 s** |

The baseline used the original local ComfyUI-Drama3 FP8 path before V5 was added. It opened one expert session per line and decoded each line immediately. Alpha kept one expert session across three independent prompts and decoded the waveforms at the end. The baseline total sums the per-line timers. Alpha uses the batch timer, which also includes shared overhead. Small differences between the displayed totals and the sum of the rows come from overhead and rounding.

Both timers include GPU preparation, prompt processing, generation, decoding and WAV writing. They exclude Python startup, initial checkpoint mapping and reference encoding. Any first-use compilation inside a timed region counts. Including worker initialization and reference processing, Alpha took **61.37 s**. Its generation RTF was **3.21**, or about 3.21 seconds of generation per second of speech. Playback starts after decoding.

## What stayed the same

- One Windows x64 machine with an i7-12700F, RTX 3080 10 GB, 32 GB RAM and NVMe storage. Both runs used PyTorch 2.12.1+cu130. Alpha used Python 3.13.15, CUDA Toolkit 13.2, driver 610.88 and ComfyUI 0.46.3.
- The model retained the original FP8 expert values, FP32 block scales and BF16 backbone. The three prompts, seeds and encoded synthetic reference matched. Sampling used temperature 1.0, top-p 0.9 and top-k 0.
- The comparison read the float32 samples directly from mono 44.1 kHz WAVs. It checked sample bytes independently of WAV container metadata, then compared all ten codec streams for each line.

![Waveform envelopes of the original local FP8 and Alpha outputs. All three difference traces are zero.](figures/pcm.svg)

The chart displays the minimum and maximum of each 1,024-sample window. The numerical comparison used **every sample**. Subtracting the two recordings before plotting produced the orange difference trace.

| Line | PCM samples | Codec frames | Codec IDs | Different samples | Different IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mandarin A | 149,504 | 73 | 730 | 0 | 0 |
| Japanese | 194,560 | 95 | 950 | 0 | 0 |
| Mandarin B | 344,064 | 168 | 1,680 | 0 | 0 |
| **Total** | **688,128** | **336** | **3,360** | **0** | **0** |

The maximum absolute PCM difference was **0.0**. The Alpha and V5 Lab runs also matched byte for byte on the expert routes. The original baseline did not save routes, so its comparison covers PCM and codec IDs only.

## How the results varied across builds

![Archived generation times from local FP8 through V5 Lab and public Alpha. V3 and V4 Max are two-run means.](figures/history.svg)

| Workflow | Recorded times (s) | Time used (s) | Baseline time ÷ recorded time |
| --- | ---: | ---: | ---: |
| Local FP8, line by line | 401.59 | 401.59 | 1.00× |
| V1 | 107.65 | 107.65 | 3.73× |
| V2 | 64.31 | 64.31 | 6.24× |
| V3 | 55.17 / 53.92 | 54.54 | 7.36× |
| V4 Max | 41.77 / 41.07 | 41.42 | 9.70× |
| V5 Lab | 39.01 | 39.01 | 10.29× |
| **Public Alpha** | **50.09** | **50.09** | **8.02×** |

The lab batch used 98 host slots per layer, compared with 29 in the public Alpha run. That gave the lab build a larger cache for expert reads. The **10.29×** observation belongs to that lab run. Each row uses the mean of the available FP8 fidelity batches shown, calculated before rounding. The archived V1 through V5 batches in this table also matched the baseline PCM and codec IDs.

### Interpreting the ratios

These historical measurements compare two workflows on one machine. Batching, initial free memory and cache state all varied. At the first device log, available system RAM was 16,025 MiB for the baseline, 20,811 MiB for Alpha and 23,828 MiB for V5 Lab. The baseline allowed 410, 470 and 602 frames respectively, while Alpha allowed 1,024 frames per line. All three lines ended before either limit.

These numbers describe the tested hardware and inputs. They cannot isolate the effect of a single optimization or predict a universal speedup over other upstream versions. The [numerical summary](benchmark-data.json) includes the individual timings and hashes. The reference clip, prompts, codebook arrays and voice data remain private. To measure another setup, use the same authorized reference, seeds and text in both runs, record available memory and time the same stages. The [comparison tool](../tools/compare.py) expects runs that both recorded route bytes.

## Weight checks

The official inputs were checked against [the input manifest](../tools/model.json). Repacking and reading back 40,960 sections covered 10,240 experts, two projections each and their block scales.

| Asset | Bytes | SHA-256 |
| --- | ---: | --- |
| Model | 38,582,507,776 | 444b5ebd16b797bc3170e29bf5d9f46060cbc704f9f620da7ee479c83390359c |
| Codec | 1,565,647,484 | 90e21f45f8a12e0234c2453b7ad0ff78945e73fad68b26cc5cd1a796e526c6ec |
| Expert pack | 32,220,119,040 | 9ee03bccad57fa0f3d2b837dc1e1d74f94e82d137e13c3c4004308aeb44dfc11 |

## Additional checks and limitations

- The two-line no-reference plan produced Mandarin and Japanese. The ComfyUI adapter produced the same PCM, codes and routes as CLI for the first line. Compare the raw WAV, since the UI preview goes through a separate FLAC conversion.
- An early reference run stopped with route wait error -50. The Alpha corrected an unreachable thread-yield branch and extended the per-stage GPU wait from 80 to 400 ms. The complete three-line run above then succeeded. A timeout aborts the run. A CUDA graph teardown warning can still occur.
- Only one system and short lines were tested. The long-reference validator was tested with a synthetic 66-second input. Full synthesis at this length, multi-character performance, other GPUs, and streaming have not been certified.
- Offline model conversion used an existing set of official source shards. The download option uses the same pinned manifest. A complete network transfer of the model has not been tested in this Alpha.
