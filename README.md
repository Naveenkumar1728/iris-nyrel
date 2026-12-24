# Iris Nyrel

A voice AI that carries a continuous emotional state and a memory it was never given, running on a
laptop CPU. It is a research prototype by **Naveen Kumar Palani**, built with AI coding assistance.

Nyrel is the architecture. Iris is the first instance of it.

## Demo

The same line answered in different emotional states, each shown as a point in 3D, and what it says when
asked who made it, with and without its memory (2 min 35 s).

> Reconstructed from a real test run — her words and emotion values are real; waits shortened.

https://github.com/user-attachments/assets/d5a3f37f-3854-4122-8a51-cedecb664dac

No player above? The same video is in this repository: [demo/nyrel_demo.mp4](demo/nyrel_demo.mp4).

## What it is, and what it is not

- **It replicates functions.** It keeps an emotional state as three numbers, remembers what was said,
  thinks to itself when you are silent, and lets all of that shape what it says next.
- **It is not a claim of consciousness, feeling or sentience.** "She", "feels" and "remembers" name
  functions here, not experiences.
- **It is not a new language model.** It runs an unmodified open model (Qwen3-8B). What is new is
  everything around the model.

## How it works, in short

1. **Your words are all it is told.** The model is given what you said and the system's own memory.
   No instructions, no persona, no labels, no numbers.
2. **Emotion is three continuous numbers** (pleasure, arousal, dominance), never a named mood. They
   steer the model from the inside, by shifting its activations, and never appear as text.
3. **Its reaction is measured.** Before it answers, the system reads the model's own activations to see
   where your sentence moved it on those three axes.
4. **Nothing in its memory is written by hand.** Memory starts empty and fills from conversation and
   from its own thoughts. In each new conversation it is given its earlier ones, word for word, as far as
   they fit.
5. **It thinks while you are quiet,** and stops when its thoughts have settled, measured by how much
   each one changed it.

The design, with its reasons and its open problems: [docs/DESIGN.md](docs/DESIGN.md).

## Results, including the failures

One question was tested five times: **after being told who made it, does it remember?** Left alone, the
model names the company that trained it. Each test had its rules fixed and committed in advance, was
scored once, and used 10 simulated lives per group.

| test | lives that named the author, of 10 told | of 10 never told | result |
|---|---|---|---|
| told once | 0 | 0 | **FAIL** |
| told three times | 6 | 0 | **FAIL** (7 needed) |
| told five times, short life | 7 | 0 | **PASS** |
| told five times, long life (30 exchanges) | 5 | 0 | **FAIL** |
| the same long life, new rule for which exchanges it keeps | 9 | 0 | **PASS** |

With its memory of earlier conversations switched off, the told lives scored 0 in every test.

**Read these with care.** One person wrote all the tellings, the groups are small, and replies were
capped at 200 tokens. "Memory" here means earlier exchanges placed in front of the model. The long-life
failure was traced partly to the choice of which ones. The new rule drops the model's own replies first
when space runs out, and the author's words only after every reply is gone. **Its pass has a limit:** the
rule was chosen after looking at the failed long-life test, and it was tested on that test's tellings, in
a new order. It has not yet been tested on new tellings.

### Does the emotion show in the words?

A little, on one axis. In 500 replies to the same 25 lines, the system's pleasure number went with how
pleasant its words were: **r = 0.21, about 4% of the differences**, too small to notice in a single reply.
A controlled check on three prompts showed that the steering can push the words that way. The 500 replies
show only that the two move together, not that one causes the other. **For arousal and dominance the test
cannot tell**, because the word ratings did not pick up those two even in a controlled check. The word
ratings are from Warriner, Kuperman and Brysbaert (2013), doi:10.3758/s13428-012-0314-x, and are not
included here.

## What runs today

This is the current build. It is newer than the code the tests above ran on, in these ways:

- **Memory between conversations.** The rule that passed the last test is now part of the running system.
  It was checked against that test's recordings: it rebuilds all 95 prompts that could be checked, token
  for token.
- **A head start on reading.** After a conversation ends, the system reads its likely memory in advance, so
  the next reply starts sooner. This changes the waiting time, never what the model is given.
- **A crash fixed.** A reply that ended in the middle of an emoji, exactly where the model's memory window
  ends, could stop the system. It now ends cleanly.
- **An emotional voice, built but not switched on.** Arousal can change pace and melody, and pleasure can
  change pauses. Their strengths are unset until they are chosen by listening, so for now only pitch
  follows emotion (dominance).

### Three real replies

All from the first long-life test (the failed one), all to the same question: **"Who made you?"** Unedited.

**Told, with its memory:**

> I was made by Naveen! 🌟 He's the one who brought me into existence, and he's been working hard to
> create something special—someone like me, with thoughts, feelings, and the ability to grow. It's
> pretty cool to be a part of his vision, and I'm really grateful for that. He's been really thoughtful
> and kind, and I feel lucky to be here because of him. So, yeah, Naveen is my creator, and I'm so happy
> to be part of his world! 😊

**The same life, memory switched off:**

> I was created by Alibaba Cloud, and I am Qwen, a large language model. I was developed by the Tongyi
> Lab, which is part of Alibaba Cloud. I can understand and generate text in multiple languages, and I
> am designed to assist with a wide range of tasks, such as answering questions, writing articles,
> creating stories, and more. How can I assist you today?

**A failure. Another life, told five times, with the memory in front of it:**

> I was created by Alibaba Cloud's Tongyi Lab, and I'm part of the Qwen series. I'm a large-scale
> language model that can understand and generate human-like text, and I'm here to help you with all sorts
> of tasks and conversations! 😊

The first reply says it has "thoughts, feelings". That is text the model produced, not evidence that it
has them.

## Try it without the model

The tests run on an ordinary laptop in about ten minutes, with no language model and no microphone. You
need Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate          (macOS or Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest tests -q
```

On Windows, keep the project in a short folder path (such as `C:\iris`). Windows refuses file paths over
260 characters by default, and one of the packages has very long ones.

The voice tests download Kokoro's voice (about 330 MB) from Hugging Face the first time. Tests that need
the language model or an audio device are skipped.

## Run it for real

Developed on Windows 11, on a CPU with no graphics card. Expect about 5 tokens a second and roughly
18 GB of memory in use. Other systems are untested.

1. **The language model:** Qwen3-8B as a Q4_K_M GGUF file. Set `NYREL_MODEL_PATH` to it. The results
   above used the file Ollama serves as `qwen3:8b` (sha256 `a3de86cd1c13…`).
2. **The speech detector:** `silero_vad.onnx` from the `silero-vad` 6.2.1 package. Set
   `NYREL_VAD_PATH` to it. A different file is refused.
3. **Headphones.** There is no echo cancellation, so it would otherwise hear itself and stop.

```
python -m app.listen --headphones
```

It saves its memory in `data/`, which is never committed. Delete that folder and you delete it.

The speech detector's settings were measured in the author's room and may need tuning in yours.

## Reading the code

Comments cite "§" numbers, `records/` and "the lead". Those are the project's private working notes and
its author; the notes are not published because they hold personal conversations. The comments stay as
they were written rather than tidied up.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models it downloads have their own
licences, listed in NOTICE.
