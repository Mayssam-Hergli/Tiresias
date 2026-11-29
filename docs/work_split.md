# Work split (8 days)

| Day | Mayssam | Youssef |
|---|---|---|
| 1 | Hardware with Youssef: button + buzzer wiring, ~700 Hz tone firmware | Hardware with Mayssam: key-logging firmware, recorder (audio + key log) |
| 1–2 | — | Repo data contracts, fist simulator |
| 2 | Python DSP front end: Goertzel, bandpass, AGC, envelope, durations | Label alignment (cross-correlation) + dataset loader (2–3) |
| 3 | Recording session: protocol, consent, keyers (~10 min each) | |
| 3–4 | Baselines B0 (fixed threshold) and B1 (adaptive k-means) | Decoder M1 (durations, BiGRU + CTC) |
| 4 | Live pipeline (real-time streaming) | Decoder M2 (spectrogram, CNN + GRU + CTC) on recorded files (4–5) |
| 5–6 | Operator identification: fist features, XGBoost, unknown flag, t-SNE | |
| 6 | Live dashboard: spectrogram, envelope, text, operator name | Noise experiments E1–E3 |
| 7 | **Both:** integration (plug M2 + operator ID into the live pipeline), bug fixing | **Both** (with Mayssam) |
| 8 | **Both:** report + 2 full demo rehearsals | **Both** (with Mayssam) |

## Gates

| Gate | When | Criterion |
|---|---|---|
| **G1** | end of day 3 | labelled data |
| **G2** | end of day 4 | live demo running with B1 |
| **G3** | end of day 6 | build freeze |

**Definition of done:** live decoder works through noise (B0, B1, M1, M2), noise experiments run,
operator ID shown on the dashboard.

**Bonuses**, only once done is reached and never after day 6: language model, live adaptation to a new
fist, extra decoders.
