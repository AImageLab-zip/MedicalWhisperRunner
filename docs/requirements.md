# Requirements and trials

One list for what the service must do and how far each point has been tried. **Real**: with the model on a card,
through the official OpenAI client. **Simulated**: stand-ins for the workers and for Slurm. **No**: not tried yet.

## Stages

1. Measures of the model on each kind of card
2. Workers, queue and jobs, with Cohere Transcribe 2
3. OpenAI's API, and failures
4. Load and balancing
5. A second model, Qwen3-ASR 1.7B: own queue, own Python environment, started by the first request
6. Meetings with speakers, on demand: text from Cohere, and a small model that tells who speaks

Stages 5 and 6 do not delay the start of the service with Cohere. The code already keeps queues, jobs and
environments by model (`gateway/config.py`, `MODELS`).

## API

| Requirement | Tried |
|---|---|
| Files: json, text, srt, vtt, verbose_json with word and segment times | Real |
| Files: `stream=true` | Real |
| Live: deltas that only add text, a corrected final text | Real |
| Live: manual commits, short-lived keys | Simulated |
| Errors in OpenAI's format; unknown model 404; keywords, speaker labels refused | Simulated |
| Several clients and keys at once | Real (12 requests, 2 keys) |
| Full queue: 429 with `Retry-After` | Simulated |
| Audio and text never stored nor logged | By construction: memory only, read-only container |

## Jobs

| Requirement | Tried |
|---|---|
| Only the gateway submits; always one Cohere job; at most 4 in all | Simulated |
| Job killed at work: another starts, its pieces are done again, no request lost | Simulated |
| Worker that hangs, or a running job whose worker does not call in: cancelled after a tolerance, replaced | Simulated |
| `squeue` empty, failing or stuck: no job submitted, none cancelled | Simulated |
| `sbatch` without an answer that did create the job: found, not doubled | Simulated |
| Gateway restarted: finds its jobs and keeps them | Simulated |
| Every card taken: one job waits, no others are submitted | Simulated |
| Partition gone: the reason in the status, no other partition | Simulated |
| Jobs that keep dying: growing waits, never giving up | Simulated |
| Pause and resume | Simulated |
| Second model: started on demand, last in precedence, gives its extra workers up | Simulated (counts only) |

There is no lock held by the jobs themselves: a worker is useful only through its connection to the gateway, which
sees every one of them, so a job too many is noticed and ends when idle.

## Load

Live speakers together with a 60-minute file. `final`: seconds from the pause that ends a sentence to its final text,
median / 95%. Simulated workers take the times measured on a GTX 1080 Ti.

| Speakers | 1 worker, simulated | 2 workers, simulated | 3 workers, simulated |
|---|---|---|---|
| 1 | 0.46 / 0.91 | 0.46 / 0.77 | 0.46 / 0.78 |
| 4 | 0.73 / 1.39 | 0.46 / 0.87 | 0.43 / 0.74 |
| 8 | 1.43 / 2.98 | 0.70 / 1.85 | 0.49 / 1.15 |
| 16 | 3.24 / 5.57 | 1.55 / 3.54 | 0.84 / 2.31 |

**Real**, one worker on an RTX 2080 Ti, same test (40 seconds of speech each; PyTorch and CUDA held 4.6 GiB after it):

| Speakers | Final text | First words of a sentence |
|---|---|---|
| 1 | 0.62 / 1.60 | 1.90 / 1.95 |
| 4 | 0.82 / 1.66 | 2.61 / 3.51 |
| 8 | 1.06 / 1.73 | 2.84 / 4.71 |
| 16 | 1.23 / 2.51 | 3.63 / 5.51 |

The first words need two passes that agree, so they never come before about 1.9 seconds. More than one real worker: not
tried.
