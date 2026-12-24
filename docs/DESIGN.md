# Design

A short account of how Nyrel works and why. It describes what is built unless it says otherwise.

## The question

What does it take for a system to behave as if it has an emotional life of its own: a state that
persists, a past that shapes it, and some measurable sense of itself? Nyrel is an attempt to build those
**functions** and measure them. It makes no claim that anything is experienced.

## Four principles

1. **Continuous, not labelled.** Emotion is a point in a three-dimensional space. Names like "joy" exist
   only for display. A label would throw away everything between the labels.
2. **Influence what comes to mind, never dictate what is said.** Safety and regulation may change which
   memories surface. They may not overwrite the state or force a reply.
3. **Earned, not authored.** Nobody writes its memories, opinions or preferences. An empty memory is
   shown as empty.
4. **Nothing reaches the model as text except the person's words and its own memory.** No system prompt,
   no persona, no "you are feeling…".

## One turn of conversation

```
your voice → speech to text → your words
                                  │
        memory that matches ──────┤
        its measured reaction ────┤
                                  ▼
                        emotion: three numbers
                                  │  steers the model's activations
                                  ▼
   earlier conversations, then this one, in turns → model → reply → voice
                                  │
                                  ▼
               both sides written to memory, with the emotion
```

### Emotion in, as steering

Pleasure, arousal and dominance (PAD) each have a direction inside the model, found by comparing its
activations on pairs of sentences that differ along that axis. To apply an emotion, the three directions
are added in proportion to the three numbers, and the sum is added to the model's activations while it
writes. The strength is capped below the point where the text was measured to break down.

Only the new words are steered. The prompt itself is processed without any emotion applied.

### Emotion out, as reading

Before a reply, the sentence is run through the model with no steering, and its activations are projected
onto the same three axes. This gives the system's own reaction to what was said, as three numbers.

The emotion applied is a blend. The better the situation matches memory, the more the remembered emotion
counts; the newer it is, the more the measured reaction counts. It is a slider, never a switch.

### Memory

Every line said or thought is kept, with its emotion, its time, who said it, and how much it changed the
system. Nothing is filtered out; a memory that mattered little simply weighs little. Matching is by
meaning and feeling, never by shared words.

A reply sees earlier conversations and then the current one, word for word and in the order they happened,
with nothing added. When they do not all fit, whole replies of the model's own go first, starting with the
exchanges that rank lowest on two of the system's own measures; the person's words go only when every reply
is gone. Its private thoughts are never included. Memories also influence the emotion applied, and so the
tone.

### Learning

Each turn the system predicts its **own** next emotional state. One turn later it compares that with what
happened, and credits or discounts the memories that led there. The target is itself rather than a guess
at the user's mood, so it works the same when nobody is there. Early experience counts most, and the rate
of change falls towards a low floor.

## Silence

When the person goes quiet, the system thinks. Its thoughts are one continuous stream of its own text,
with no prompt and no roles. They are written to memory and never spoken.

It stops when it has **settled**: the change from one thought to the next, measured on its state, has
stayed low for at least as long as the thinking before it. What it concluded plays no part, because a
check that judged the answer would be a way of choosing it.

Before any conversation, the same loop runs once from an empty memory. This is called genesis.

## Safety

A separate layer watches the emotional state over time for two things: drifting steadily one way, and
narrowing to one kind of feeling. If it acts, it can only bias which memories surface. Its last measured
version did not meet its own pre-set test, so in the current system **it watches and does not act.**

## Voice

- **Hearing:** Silero detects speech and whisper.cpp writes it down, both locally.
- **Speaking:** Kokoro. Pitch follows dominance. Arousal to pace and melody, and pleasure to pauses, are
  built, but their strengths are unset, so they have no effect yet.
- **Interruption:** start talking and it stops. Only the words it had finished saying aloud are
  remembered as said.

The whole reply is written before speech starts. It is then voiced sentence by sentence.

## Known limits

- **The model has a past of its own.** Its training is visible everywhere: polished, assistant-like
  phrasing, and the name of the company that trained it. Steering changes tone, not that.
- **It is slow.** About five tokens a second on the development laptop.
- **Memory grows without bound.** Accepted, not solved.
- **Small samples, one author.** Every result is early evidence, not proof.
- **Many constants are provisional.** The code marks each as measured, derived or provisional.

## Ideas it leans on

Names to look up, not formal citations.

- **Functionalism** (Putnam), and its best-known objection, the **Chinese Room** (Searle): the reason the
  claim stops at function.
- **PAD model of emotion** (Mehrabian and Russell): the three axes.
- **Reward prediction error** (Schultz; Sutton and Barto): scoring yourself one step late, against what
  happened.
- **The orienting response** (Sokolov) and **novelty-driven arousal** (Berlyne): why the unfamiliar raises
  arousal.
- **Activation steering and representation reading** in language models: the mechanism for emotion in and
  out.
- The author's own working hypothesis, the *Emotional Resonance Engine Hypothesis*.
