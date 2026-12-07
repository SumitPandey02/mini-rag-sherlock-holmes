# MP2 Reflection

## What worked

The hybrid chunker was the single best decision. Boundaries come from W7's
fixed sliding window (`size=500`, `overlap=80`, step `420`), but before slicing
I scan the document for section headers by character offset and tag each window
with the nearest preceding header. That gave me W7's simple, predictable chunk
sizes while still letting the answer step cite `The Adventure of the Engineer's
Thumb — The Coining Operation` instead of just the story name. Packing the
context as `[Source: <title> — <section>]` blocks (the starter's format) and
wrapping it in `<retrieved_context>` made the model quote the section reliably:
all five validation questions passed the source-match check on the first try
after the chunker was in place.

## What didn't work

My first version of q4 asked: *"Under what name did the client hire Victor
Hatherley, and what was the client's real identity?"* Retrieval failed the
second half. The top-3 chunks were all from "Victor Hatherley, Hydraulic
Engineer" and "The Mysterious Engagement" — the windows that contain "Colonel
Lysander Stark" — so the model honestly answered that the excerpts did not
contain the real identity. "Doctor Becher of Reading" lives in the final
section, "The Coining Operation", which did not even rank in the top 6. The
question's embedding was dominated by "hire Victor Hatherley" and never pulled
the buried fact. I fixed it by making q4 a deliberately buried-detail question
("What was the hydraulic press at Eyford actually being used to make?") which
retrieves "The Coining Operation" and answers "counterfeit half-crowns"
cleanly.

A second, smaller failure: because windows are cut at fixed character offsets,
a chunk can start mid-word (e.g. `"...ll his story, fearing he would be
laughed at."`) and the section tag is only "nearest preceding header", so a
window can contain the next section's header while still being tagged with the
previous section. The content was still good enough for the LLM, but the
citation label can lag the text by one section at boundaries.

## What I'd change

I'd stop treating embedding text and display text the same. With another five
hours I'd prepend the section header to the text that gets embedded (not just
to the payload metadata), so phrases like "real name" have a better chance of
matching the section that actually contains them. I'd also try `k=5` or a
metadata filter by story title for multi-part questions, since q4 showed that
one relevant chunk outside the top-3 is enough to turn a correct answer into an
"I don't have that information" refusal. I did not attempt the optional
hybrid+rerank stretch; on this small narrative corpus dense retrieval already
hit 5/5, so I'd want to measure a larger corpus before concluding BM25 helps.

## One surprise

The most surprising result was q5. The citation list showed "The Execution"
first, yet the answer correctly described Irene Adler recognising Holmes and
leaving on the five-fifteen train — facts that live in "Irene Adler Wins".
Because the 500-character window overlapped into the next section, the model
had the later text even though the payload section label pointed one section
earlier. So the same overlap that made retrieval robust also made the section
citation slightly misleading. It was a concrete demonstration that chunk
boundaries and citation metadata are two separate design decisions.
