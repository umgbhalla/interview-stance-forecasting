# decode-predict

Shortest end-to-end pass of a person decode-and-predict pipeline. Subject: Ben Affleck (public interviews and podcasts).
Non-LLM twins first, scored on a frozen 80/20 time split. Plan: orbit board #decode-predict thread 4381 (posts 4401, 4404, 4409).

Stages: ingest -> split (frozen, hash posted before any model) -> records (LLM, verbatim-quote cited) -> questions -> features -> twins -> score.

Secrets: copy .env.example to .env (gitignored). Raw transcripts and audio stay local (data/raw, gitignored); only the
manifest, splits and derived records go to the private HF dataset umgbhalla/decode-predict-stage1.
