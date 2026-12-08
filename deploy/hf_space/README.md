---
title: Personal Research Portal
emoji: 📚
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Cited answers over research on LLMs in business analytics
---

# Personal Research Portal: public demo

Ask a question about LLMs in business analytics and get an answer that cites the paper chunks it used. If the model
cites anything it was not shown, or nothing at all, the portal answers "Not found in the corpus." instead.

This Space runs the tuned v2 pipeline (MiniLM cross-encoder reranking, a fixed refusal check) with Gemini 3.1
Flash-Lite generating, over the 27 openly licensed papers of the 64-paper corpus. The code, the benchmark report and
the full corpus (run locally with `make demo`) are at
[github.com/torqueda/Personal-Research-Portal---RAG](https://github.com/torqueda/Personal-Research-Portal---RAG).
