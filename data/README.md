# Training data

`shakespeare.txt` is the "tiny Shakespeare" text: about 1.1 million characters taken from plays by William Shakespeare (public domain), as collected in Andrej Karpathy's char-rnn project (https://github.com/karpathy/char-rnn).

You can train VeloGPT on any plain text file (UTF-8):

```sh
velo run --release velogpt.velo train --data my-text.txt --out models/my-model.json
```
