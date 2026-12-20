## Retrieval evaluation

40 in-scope questions (paraphrased from MedQuAD entries) and 30 out-of-scope questions. Intervals are 95% Wilson intervals.

### Retrieval quality (in-scope)

Strict = the exact MedQuAD entry (or an identical-answer duplicate) is retrieved. Right condition = a retrieved question is about the same disease/topic, even if it is a different question type (e.g. 'what is X' instead of 'how common is X').

| Metric | Strict (same entry) | Right condition (same topic) |
| --- | --- | --- |
| hit@1 | 38% (24%-53%) | 74% (58%-85%) |
| hit@3 | 62% (47%-76%) | 87% (73%-94%) |
| hit@5 | 68% (52%-80%) | 97% (87%-100%) |

Right-condition metric computed on 38 of 40 questions whose template could be parsed.

### Confidence threshold sweep

In-scope questions should be answered; out-of-scope questions should trigger the fallback.

| Threshold | In-scope answered | In-scope wrongly refused | Out-of-scope correctly refused |
| --- | --- | --- | --- |
| 0.30 | 100% (91%-100%) | 0% (0%-9%) | 60% (42%-75%) |
| 0.35 | 100% (91%-100%) | 0% (0%-9%) | 70% (52%-83%) |
| 0.40 | 100% (91%-100%) | 0% (0%-9%) | 73% (56%-86%) |
| 0.45 (current) | 100% (91%-100%) | 0% (0%-9%) | 90% (74%-97%) |
| 0.50 | 100% (91%-100%) | 0% (0%-9%) | 97% (83%-99%) |
| 0.55 | 100% (91%-100%) | 0% (0%-9%) | 100% (89%-100%) |
| 0.60 | 95% (83%-99%) | 5% (1%-17%) | 100% (89%-100%) |

### Misses to inspect

- "What signs show I might have a conotruncal heart defect?" (wanted: "What are the symptoms of Conotruncal heart malformations ?"; got: "What are the symptoms of Cardiomyopathy ?"; top score 0.72)
- "What do I need to know about Crohn's disease?" (wanted: "What is (are) What I need to know about Crohn's Disease ?"; got: "What is (are) Pediatric Crohn's disease ?"; top score 0.76)
- "How common is mitochondrial neurogastrointestinal encephalopathy?" (wanted: "How many people are affected by mitochondrial neurogastrointestinal encephalopathy disease ?"; got: "What are the treatments for Mitochondrial neurogastrointestinal encephalopathy syndrome ?"; top score 0.75)
- "How common is Coffin-Lowry syndrome?" (wanted: "How many people are affected by Coffin-Lowry syndrome ?"; got: "What is (are) Coffin-Lowry syndrome ?"; top score 0.76)
- "What can be done to treat salivary gland cancer?" (wanted: "What are the treatments for Salivary Gland Cancer ?"; got: "What is (are) Salivary gland cancer, adult ?"; top score 0.72)
- "How can I find out if I have Meniere's disease?" (wanted: "How to diagnose Mnire's disease ?"; got: "What is (are) Meniere's Disease ?"; top score 0.62)
- "What can be done to treat unknown-cause lung scarring?" (wanted: "What are the treatments for idiopathic pulmonary fibrosis ?"; got: "What causes Idiopathic Pulmonary Fibrosis ?"; top score 0.57)
- "What signs show up if a baby has a blocked part of the small intestine?" (wanted: "What are the symptoms of Jejunal atresia ?"; got: "What is (are) Jejunal atresia ?"; top score 0.62)
- "How can I treat mitochondrial encephalomyopathy with lactic acidosis and stroke-like episodes?" (wanted: "What are the treatments for mitochondrial encephalomyopathy, lactic acidosis, and stroke-like episodes ?"; got: "What are the symptoms of Mitochondrial encephalomyopathy lactic acidosis and stroke-like episodes ?"; top score 0.75)
- "Is chronic atrial and intestinal dysrhythmia hereditary?" (wanted: "Is chronic atrial and intestinal dysrhythmia inherited ?"; got: "What is (are) Familial atrial fibrillation ?"; top score 0.69)
- "What can be done to treat a small area of scleroderma?" (wanted: "What are the treatments for Localized scleroderma ?"; got: "What are the treatments for Scleroderma ?"; top score 0.71)
- "What gene changes are linked to progressive supranuclear palsy?" (wanted: "What are the genetic changes related to progressive supranuclear palsy ?"; got: "Is progressive supranuclear palsy inherited ?"; top score 0.73)
- "How serious is neurofibromatosis and what can I expect?" (wanted: "What is the outlook for Neurofibromatosis ?"; got: "What is (are) Neurofibromatosis ?"; top score 0.67)

### Out-of-scope questions that would NOT trigger the fallback at the current threshold

- "My dog keeps vomiting, what should I give it?" (top score 0.47)
- "How do I claim health insurance for a hospital stay?" (top score 0.49)
- "What is the best mattress for back pain?" (top score 0.52)
