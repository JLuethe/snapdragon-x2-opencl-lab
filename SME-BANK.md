# Persistent SME weight panels

Run bash sme-persistent.sh with the original SME test environment, then python3 sme-persistent-report.py. This fixture packs immutable 256 by 2304 weights once into 663,552 bytes including FP32 scales. Each call processes 64 activation rows. It compares grouped on-demand packing against a bank traversed in groups of 1, 4, 16, 32 and 72 quantization blocks per streaming call. No device model is changed. Q4_K needs separate bias and Q8_K handling and is excluded.

[Median timings](results/sme-bank/summary.csv) are in microseconds. Each of five samples times five calls and includes worker creation. Prepared bank timings exclude setup. All Q4_0, Q8_0 and IQ4_NL cases had NMSE below 2.5e−14 against dequantized reference products. The highest sampled temperature was 45.9°C.

| Q4_0 | One worker | Two workers |
|---|---:|---:|
| On demand |418|1154|
| Bank, 1 block |408|1421|
| Bank, 16 blocks |2007|1269|
| Bank, 72 blocks |1905|1089|

A separate initial two-worker on-demand control took 316 µs, showing considerable variability. The [alternating empty-call experiment](results/sme-bank/modes.csv) measured a median 95.2 ns additional cost per streaming call including ZA setup and clearing. This is an upper estimate for the transition alone. Disassembly confirmed SMSTART, ZERO and SMSTOP. Reducing transition count alone did not reliably improve performance.

Avoid enabling this layout by default. It expands stored Q4_0 weights and does not establish a full-model win over upstream repacking. The next controlled comparison should interleave the layouts within a process, pin each worker separately and capture CPU cycle counts.
