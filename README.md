# VeloGPT

**A small generative AI (a GPT-style language model) written only in [Velo](https://github.com/iagolirapasssos/velo-lang).**

Everything a GPT needs is Velo code in one file, [`velogpt.velo`](velogpt.velo): the matrices, the automatic gradients, the transformer layers, the tokenizers, the optimizer, the training loop and the text generation. No JavaScript, Python or C++ library does the math. The same file runs in the terminal and, through the Velo compiler in the browser, on a web page.

**Try it in your browser:** https://iagolirapasssos.github.io/velo-gpt/ (write with the trained models, or train a tiny model on your own text right on the page).

```text
$ velo run --release velogpt.velo generate --prompt "ROMEO:" --seed 3
ROMEO:
Romea, to his though man of the partongue.

CLARENCE:
Which call ment in reself, and basenst
Of with it be in the gounders ready,
Your prinks henry bear, thouse words and I have incour lead.
```

## VeloGPT Big: ask anything, in English or Portuguese

[`velogpt-big.velo`](velogpt-big.velo) runs a large open language model, **Qwen2.5 0.5B Instruct** (494 million parameters, Apache 2.0, by the Qwen team at Alibaba Cloud), with code written only in VelloScript: the GGUF file reader, the byte-level BPE tokenizer, the transformer (RMSNorm, rotary positions, grouped-query attention with a key/value cache, SwiGLU, 8-bit matrix products on every CPU core) and the sampler. It answers general questions, explains and writes code, and translates, in English, Portuguese and about 27 other languages.

**Try it in your browser:** https://iagolirapasssos.github.io/velo-gpt/big.html (downloads the 676 MB model once; a computer works better than a phone).

```sh
velo run --release velogpt-big.velo download     # 676 MB, once
velo run --release velogpt-big.velo chat
velo run --release velogpt-big.velo ask "Qual é a capital do Brasil?"
```

```text
You: What is the capital of France?
VeloGPT: The capital of France is Paris.
You: Qual é a capital do Brasil?
VeloGPT: A capital do Brasil é Brasília.
You: Write a Python function that reverses a string.
VeloGPT: Certainly! Here's a simple Python function to reverse a string:

def reverse_string(s):
    return s[::-1]
```

**How good and how fast.** On a 4-core computer (GitHub Actions) the model writes about 2 pieces of text per second after reading the question for 6 to 10 seconds; in the browser it uses one core and is slower. It is a small model by today's standards: it gets common facts and simple code right, but it can be wrong about facts, numbers and recent events, so check important answers. For better answers, `download --size 1.5b` gets Qwen2.5 1.5B Instruct (1.9 GB) and `chat --size 1.5b` uses it; it writes about 1 piece per second on 4 cores. Any GGUF file of a `qwen2` model with Q8_0, F16 or F32 weights works with `--model FILE`.

**Checked against the reference.** The workflow [`big-model.yml`](.github/workflows/big-model.yml) downloads the model and compares VeloGPT Big with the official Python code (Hugging Face `transformers`): the tokenizer gives the same token numbers on all test texts, the scores of the next token match the same 8-bit weights to within 0.00002, and the most likely next token is the same as with the full 32-bit weights. `velo run --release velogpt-big.velo test` checks the file reader, the tokenizer and the math with a tiny model.

The model is not trained here: training a model this size takes thousands of GPU hours. VeloGPT Big is the part that runs it, written in VelloScript; the small models below are the ones trained from scratch in VelloScript.

## Chat in English and Portuguese

VeloGPT Chat is a small conversation model trained on [`data/chat.txt`](data/chat.txt): thousands of short conversations in English and Portuguese, made by [`tools/make-chat-data.velo`](tools/make-chat-data.velo) from the topics in [`data/chat-intents.json`](data/chat-intents.json) (greetings, programming, AI, some science, the Velo language, jokes). Talk to it on the [web page](https://iagolirapasssos.github.io/velo-gpt/) or in the terminal:

```text
$ velo run --release velogpt.velo chat
You: hello
Bot: Hello! How can I help you today?
You: what is a neural network?
Bot: A neural network is a big function with many numbers called weights. Training adjusts the weights.
You: tell me a joke
Bot: Why do programmers like dark mode? Because light attracts bugs!
You: o que é uma variável?
Bot: Uma variável é como uma caixa com etiqueta. Você guarda um valor e usa a etiqueta para achar.
You: quem te criou?
Bot: O Prof. Iago Lira me criou com a Velo, a linguagem de programação dele.
```

It answers well inside those topics and guesses outside them, because it is tiny and learned from a small set of conversations. To teach it more, add topics to `data/chat-intents.json`, run `velo run tools/make-chat-data.velo` and train again:

```sh
velo run --release velogpt.velo train --data data/chat.txt --chat yes --tokenizer bpe --merges 384 --context 96 --dim 64 --layers 2 --heads 4 --batch 12 --steps 2000 --out models/my-chat.json
velo run --release velogpt.velo chat --model models/my-chat.json
```

## What is inside

| Part | What it does |
|---|---|
| `Rng` | xorshift32 random numbers, so training gives the same result on every computer |
| `Tensor` and the tape | 2D matrices stored as flat lists; every operation records how to send gradients back (reverse-mode automatic differentiation) |
| `linear`, `add`, `gelu`, `layer_norm`, `embed`, `attention`, `cross_entropy` | the operations of a transformer, each with its forward and backward pass |
| `GPT` | a decoder-only transformer: token and position embeddings, pre-norm blocks with causal multi-head self-attention and a GELU MLP, a final norm and the output layer |
| `AdamW`, `lr_at` | the AdamW optimizer with weight decay, gradient clipping, warm-up and cosine learning-rate decay |
| `Tokenizer` | a character tokenizer, and a byte-pair encoding (BPE) tokenizer that learns word pieces from your text |
| `Generator` | text generation one token at a time with a key/value cache, temperature, top-k and top-p sampling |
| `Chat` | conversations: keeps the earlier turns that fit in the context and stops each answer at the end of its line |
| `model_to_map`, `model_from_map` | save and load models as JSON |

The model part uses only Velo's standard `math` module (`exp`, `sqrt`, `tanh`, `log`, `cos`). The terminal commands also use `fs`, `json` and `time` to read and write files, and the web page uses `dom`.

Every gradient is checked against a numerical estimate by `velo run velogpt.velo test`.

## Quick start

1. Install Velo: download the `velo` program for your system from the [Velo releases](https://github.com/iagolirapasssos/velo-lang/releases/latest), or see [the install guide](https://iagolirapasssos.github.io/velo-lang/#install).
2. Download this repository and open a terminal in its folder (the commands need `velogpt.velo` and the `models` folder next to you):

```sh
git clone https://github.com/iagolirapasssos/velo-gpt
cd velo-gpt
```

   Without git: green **Code** button, **Download ZIP**, unzip it and open the `velo-gpt-main` folder in the terminal.
3. Run it:

```sh
# write text with the model that comes with the repository
velo run --release velogpt.velo generate --prompt "ROMEO:"

# talk with the chat model, in English or Portuguese
velo run --release velogpt.velo chat

# check that everything works (gradients, cache, tokenizers, learning, saving)
velo run velogpt.velo test

# train your own model on any text file
velo run --release velogpt.velo train --data my-text.txt --out models/my-model.json --steps 2000
velo run --release velogpt.velo generate --model models/my-model.json --prompt "Once"
```

`--release` turns off Velo's run-time type checks, which makes the number crunching about three times faster. Run `velo run velogpt.velo help` for every option.

## The models in this repository

Both were trained on [`data/shakespeare.txt`](data/README.md) (about 1.1 million characters of Shakespeare's plays) on one CPU core of a cloud computer.

| Model | Tokens | Parameters | Training | Validation loss |
|---|---|---|---|---|
| [`models/shakespeare-char.json`](models/shakespeare-char.json) | 65 characters | 112,577 | 3,000 steps, about 55 min | 1.83 per character |
| [`models/shakespeare-bpe.json`](models/shakespeare-bpe.json) | 321 word pieces | 145,601 | 3,000 steps, about 62 min | 3.33 per word piece |

Both have 2 layers, 4 attention heads, width 64 and a context of 64 tokens, and were trained with batches of 12:

```sh
velo run --release velogpt.velo train --steps 3000 --batch 12 --eval-every 250 --out models/shakespeare-char.json
velo run --release velogpt.velo train --tokenizer bpe --merges 256 --steps 3000 --batch 12 --eval-every 250 --out models/shakespeare-bpe.json
```

The two losses can't be compared directly: a word piece holds about two characters, so it is harder to guess than one character.

[`models/chat-en-pt.json`](models/chat-en-pt.json) is the chat model: 2 layers, 4 heads, width 64, a context of 96 word pieces (467 tokens in its vocabulary, learned from the conversations), trained for 2,000 steps in about 73 minutes, validation loss 0.37.

Write with the BPE model:

```text
$ velo run --release velogpt.velo generate --model models/shakespeare-bpe.json --prompt "JULIET:" --seed 5
JULIET: did forcident to fear.
My cannot branish of those natule:
So! why, grace, with God's sworth nort,
And blood from the time with the place!
I do prover I am: not them yourself;
Who were is slay; 'tis got misteed
```

These are small models (about 110 and 150 thousand parameters, about 1 MB each as JSON), so they learn the look of the text, its names, punctuation and many words, but not its meaning. Bigger models (more `--dim`, `--layers` and `--steps`) write better text and take longer to train.

## Training options

| Option | Default | Meaning |
|---|---|---|
| `--data FILE` | `data/shakespeare.txt` | text to learn from |
| `--out FILE` | `models/model.json` | where to save the model (saved each time the validation loss improves) |
| `--steps N` | 2000 | training steps |
| `--batch N` | 16 | sequences per step |
| `--context N` | 64 | how many tokens the model sees at once |
| `--dim N` | 64 | width of the model |
| `--layers N` | 2 | transformer blocks |
| `--heads N` | 4 | attention heads (`--dim` must be a multiple of it) |
| `--lr X` | 0.003 | learning rate |
| `--warmup N` | 100 | warm-up steps |
| `--tokenizer K` | `char` | `char` (one token per character) or `bpe` (word pieces) |
| `--merges N` | 256 | how many word pieces BPE learns |
| `--eval-every N` | 100 | measure the validation loss (on the last 10% of the text) every N steps |
| `--sample-every N` | 500 | print a sample while training (0 for never) |
| `--seed N` | 1337 | random seed |
| `--resume FILE` | | continue training a saved model |
| `--limit N` | | use only the first N characters of the text |
| `--chat yes` | | the text is conversations (`User:` and `Bot:` lines); the model is saved as a chat model |

Chat options: `--model`, `--temperature`, `--top-p`, `--seed` and `--say "hi|what is velo"` (answer these messages and quit). Inside the chat, `/new` starts a new conversation.

Generation options: `--model`, `--prompt`, `--tokens`, `--temperature` (0 always picks the most likely token), `--top-k`, `--top-p` and `--seed`.

## Using it from your own Velo program

`velogpt.velo` is one file. Copy the part above the `COMMANDS` line into your program (that is what `tools/build-web.velo` does for the web page) and use it:

```velo
let text = "the cat sat on the mat. the dog sat on the log. " * 40
let tok = char_tokenizer(text)
let ids = tok.encode(text)
let model = GPT(Config(tok.size(), 32, 32, 1, 4))
let opt = AdamW(model, 0.01)
let rng = Rng(1)
for step in 0..300 {
  let s = rng.below(len(ids) - 33)
  model.zero_grad()
  let loss = model.loss(ids[s:s + 32], ids[s + 1:s + 33], 1, 32)
  backward(loss)
  opt.clip(1.0)
  opt.step(lr_at(step, 300, 0.01, 20))
}
print(Generator(model, tok).generate("the ", 60, 0.5))
```

## The web page

[`web/app.velo`](web/app.velo) is the page, written in Velo with the `dom` library. [`tools/build-web.velo`](tools/build-web.velo) joins the model part of `velogpt.velo` and the page into one Velo program inside `site/index.html`, next to the models and `velo.js` (the Velo compiler for web pages). The page has English, Portuguese and Spanish.

```sh
velo run tools/build-web.velo --velojs path/to/velo.js --out site
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the tests with the newest Velo, trains two tiny models, builds the page and publishes it to GitHub Pages on every push to `main`.

## How it works, in short

1. **Tokens.** The text becomes a list of numbers: one per character, or one per word piece with BPE (which repeatedly joins the most common pair of neighbouring tokens).
2. **Forward pass.** Each token gets a learned vector plus a vector for its position. Every block normalizes, lets each position look at the earlier positions (causal self-attention with several heads), adds the result back, then passes each position through a small two-layer network. A last layer gives a score for every possible next token.
3. **Loss.** Cross-entropy measures how surprised the model is by the real next token.
4. **Backward pass.** The tape replays the operations in reverse and sends gradients to every weight.
5. **Update.** AdamW moves every weight a little in the direction that lowers the loss.
6. **Generation.** The model scores the next token, one is drawn at random (temperature, top-k and top-p shape the choice), appended, and the process repeats. The key/value cache keeps the attention keys and values of earlier tokens, so each new token costs the same small amount of work.

## License

VeloGPT uses the same license as Python: the PSF License Agreement (version 2), with VeloGPT and its author in place of Python and the Python Software Foundation. See [LICENSE](LICENSE).

The training text in `data/` is from Shakespeare's plays, which are in the public domain.

The Qwen2.5 models that VeloGPT Big downloads are not part of this repository. They are © Alibaba Cloud (the Qwen team) under the [Apache License 2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE), and are downloaded from [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF).

Made by Prof. Iago Lira ([YouTube](https://www.youtube.com/@prof.iagolira)) with [Velo](https://github.com/iagolirapasssos/velo-lang).
