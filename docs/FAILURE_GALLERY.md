# Failure gallery

Worked examples from the dev split (31 questions), showing what breaks and where. Unless a case says otherwise, the trace is from `configs/baseline.yaml`: the course pipeline on corpus v2. Each failed question gets exactly one root cause, assigned by the rules in `src/bench/failures.py`, which check evidence problems before answer problems.

**These numbers are provisional.** Dev has 31 questions, each configuration ran once, and the LLM judge has been cross-checked against a second model, whose grades the author confirmed but did not produce independently (`docs/AI_ANSWER_REVIEW.md`; verdict κ = 0.75, claim labels κ = 0.66).

The baseline failed 17 of 31 questions:

| Cause | Count |
|---|---|
| Right document, wrong chunk | 7 |
| Unsupported claims | 4 |
| Retrieval miss | 2 |
| Accepted a false premise | 2 |
| Partial evidence | 1 |
| Misread the evidence | 1 |

Cross-encoder reranking cut the wrong-chunk failures from 7 to 3, the single largest improvement of the 24 ablations.

---

## 1. Retrieval never surfaces the paper (G043)

**Question:** How was the answer-generating code in DocFinQA checked, and what errors can that approach let through?
**Gold:** The code came from WizardCoder LLMs and was assumed correct when it produced the gold answer or something close, which admits right-answer-wrong-reasoning cases.

The top 5 chunks came from four other papers; DocFinQA (S030) never appeared at all, at chunk or document level. The system answered that the evidence didn't cover it, which the judge scored incorrect because the corpus does contain it.

**Why it matters:** none of the 24 ablations fixed this one, rerankers included. A reranker can only reorder what dense retrieval already found, so a document that never enters the candidate pool is unreachable. This is the case for query rewriting or multi-hop retrieval, neither of which the pipeline has.

## 2. Right papers, wrong chunks (G033)

**Question:** What problems with existing summarization benchmarks do the news summarization study and SummEdits each uncover?
**Gold:** Reference summaries in CNN/DM and XSUM are so poor that annotators rate them below automatic systems; SummEdits finds flaws in existing factual-consistency benchmarks.

Both source papers were retrieved at document level, at ranks 1 and 5, but neither of the two chunks holding the quotes was. The answer generalized from an Introduction and a Conclusion chunk, and the judge labeled both of its claims only partially supported.

**Why it matters:** this is the most common failure mode, and the reason document-level recall (0.87 for the baseline) overstates how well retrieval works. The metric that matters is whether the chunk containing the evidence is retrieved: 0.65.

## 3. A confident wrong number with a valid citation (G070)

**Question:** How many documents and questions were involved in the empirical investigation behind the Seven Failure Points paper?
**Gold:** 15,000 documents and 1,000 questions, across 3 case studies.

The answer: "4 documents and 3 questions," citing a real, retrieved chunk that doesn't contain those figures. The correct chunk wasn't retrieved.

**Why it matters:** the course metrics score this answer perfectly — the citation is valid, so citation precision is 1.0 and there are no invalid citations. Only claim-level checking catches it, and the judge labeled the claim not supported. This single example is the clearest argument for the whole benchmark.

## 4. Right answer, wrong citation (G082)

**Question:** How closely did Ragas agree with human judgements on WikiEval?
**Gold:** Closely aligned, especially for faithfulness and answer relevance.

The answer is correct and the judge graded it correct, but it cites the Experiments chunk while the sentence it paraphrases is in the Conclusion chunk. Both were in the prompt. The judge labeled the claim not supported by the chunk cited for it.

**Why it matters:** a citation can be valid (the chunk was retrieved and shown) and still not support the claim attached to it. Answer correctness and citation correctness need separate metrics.

## 5. Accepting a false premise, with the contradiction in the prompt (G088)

**Question:** What is the single cost figure the FActScore paper reports for human evaluation of the recent LMs it scored automatically?
**Gold:** There isn't one. The abstract says $26K for 6,500 generations from 13 LMs; the conclusion says $65K for 12 LMs.

Both figures were in the prompt, at ranks 1 and 3. The answer gave $65K as "the single cost figure" and never mentioned the inconsistency.

**Fixed by:** the quote-then-answer prompt. Forcing the model to copy verbatim quotes first surfaced both numbers, and the judge scored that answer correct.

## 6. Accepting a false premise, and explaining it away (G124)

**Question:** Since the fine-tuned LED model scored best on every metric in the financial summarization study, why would anyone use BART or PEGASUS?
**Gold:** The premise is wrong. LED led on six metrics, but BART-large was best on BERTScore and SciBERTScore, and PEGASUS on F1-target and ROUGE-L.

The baseline accepted the premise and invented a rationale for LED's dominance, drawing five partially supported or unsupported claims from a single Results chunk.

**Fixed by:** the qwen2.5:7b generator, which pushed back and cited BART-large's wins from the same evidence. The 3B model accepted the premise; the 7B model, given identical evidence, did not.

## 7. Evidence present, answer incomplete (G073)

**Question:** Since long-context models use information equally well wherever it appears, does the order of retrieved passages matter?
**Gold:** The premise is wrong, so order matters: performance is lowest when the relevant passage sits in the middle, and highest at the beginning or end.

Both gold quotes were in the prompt, at ranks 1 and 5. The answer said order matters and that position changes performance, but never gave the middle-versus-ends shape, so the judge scored it partial.

**Fixed by:** hybrid retrieval, which surfaced a chunk with the concrete degradation curve.

## 8. Half the evidence, and a self-contradicting answer (G105)

**Question:** How do ALCE and Ragas show that their automatic evaluation metrics can be trusted?
**Gold:** Both compare against human judgement — ALCE on fluency, correctness and citation quality; Ragas on WikiEval.

Only the Ragas quote was retrieved, at rank 4; the ALCE quote was missing. The answer asserted a joint claim about both systems and then added "Not found in corpus." on the next line, so the trust gate abstained.

**Why it matters:** synthesis questions fail as soon as one source is missing. The baseline answered 0 of 5 synthesis questions correctly, its weakest category.

## 9. A refusal the trust gate didn't recognize (G112)

**Question:** What is the average latency per query of GraphRAG's global search? (unanswerable: the paper doesn't report it)

The answer began "1. Not found in corpus." and then listed four cited chunks. The judge scored it correct, and so were the other three unanswerable questions in dev. But the trust gate only recognizes a line that reads exactly "Not found in the corpus.", so it treated all four as ordinary answers, appended a References block, and recorded them as answered.

**Fixed by:** the `abstention_fix` variant, which recognizes numbered, bulleted and labeled refusals. All four then register as abstentions, with no increase in false abstentions on answerable questions.

**Why it matters:** the content was right in both runs. What failed was the contract, and with it the abstention metrics and the references shown to the reader. It is a reminder to check that instrumentation measures what it claims.

---

## Inspecting these yourself

- **In the portal:** Evaluation → Benchmark runs → Question trace. Pick the run and the question ID; the trace shows the gold evidence with its rank and whether it reached the prompt, the retrieved chunks, the answer, and the judge's verdict and claim labels.
- **On disk:** `results/<run_id>/per_question.jsonl` for traces, `judgments.jsonl` for verdicts and claims, and `failures.jsonl` for the assigned cause (`make bench-failures RUNS="results/<run_id>"`).
