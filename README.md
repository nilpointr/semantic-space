# semantic-space

Poke around inside a GloVe word embedding model with interactive 3D plots. Find out which words live near each other, solve analogies, and stare at the axis between "king" and "queen" until something clicks.

It won't teach you linear algebra. It will make you feel like you already understand it.

---

## What it does

Word embeddings pack the entire English language into a high-dimensional vector space where geometry encodes meaning. This tool lets you explore that space visually — via PCA-reduced 3D scatter plots you can rotate, zoom, and hover over in a browser tab.

Four commands:

| Command | What it shows |
|---|---|
| `explore <word>` | A word and its 30 nearest neighbors, colored by similarity |
| `analogy <a> <b> <c>` | Solves `a − b + c = ?` and draws the parallel arrows that make it work |
| `diff <word1> <word2>` | The direction between two words; what lies at each pole |
| `similar <word>` | Just prints similar words — no plot, no fanfare |

Model: [GloVe-wiki-gigaword-50](https://nlp.stanford.edu/projects/glove/) — 400k words at 50 dimensions. Downloads ~66 MB on first run and caches locally.

---

## Setup

```bash
pip install -r requirements.txt
python explorer.py
```

That's it. The model downloads itself.

---

## Usage

### Interactive REPL

```
python explorer.py
```

```
>> explore ocean
>> analogy king man woman
>> diff man woman
>> similar democracy
>> quit
```

### One-shot CLI

```bash
python explorer.py explore coffee
python explorer.py analogy paris france berlin
python explorer.py diff hot cold
python explorer.py similar justice
```

---

## Commands in depth

### `explore <word> [n]`

Plots a word (in red, diamond-shaped, because it's special) surrounded by its `n` nearest neighbors (default 30), colored on a blue gradient by cosine similarity. Drag to rotate. Hover for exact scores.

```
>> explore ocean
```

### `analogy <pos1> <neg> <pos2>`

The classic party trick. Computes `pos1 − neg + pos2` in vector space and returns the closest word.

```
>> analogy king man woman
  king − man + woman  ≈  queen
  Top 5: ['queen', 'monarch', 'throne', 'princess', 'elizabeth']
```

The plot draws two arrows — `neg → pos1` and `pos2 → result` — which should look parallel. That parallelism is the whole point.

### `diff <word1> <word2>`

Computes the unit direction from `word2` to `word1`, then scores every word in the vocabulary by its projection onto that axis. Prints the poles and plots the result.

```
>> diff man woman
  Direction: woman → man
  + pole: ['he', 'his', 'him', 'himself', 'mr', ...]
  − pole: ['she', 'her', 'herself', 'ms', 'mrs', ...]
```

Try `diff fast slow`, `diff past present`, or `diff london paris`.

### `similar <word> [n]`

Prints the top `n` most similar words (default 15) with scores. No plot — sometimes you just want text.

---

## Dependencies

- **gensim** — model loading and similarity search
- **scikit-learn** — PCA (reducing 50 dims to 3)
- **plotly** — interactive 3D plots in the browser
- **numpy** — everything in between

---

## Credit

Inspired by [3Blue1Brown](https://www.youtube.com/@3blue1brown) — specifically the video
**[Transformers, the tech behind LLMs | Deep Learning Chapter 5](https://www.youtube.com/watch?v=wjZofJX0v4M)**,
which visualizes word embeddings and the king − man + woman = queen analogy better than
anything else on the internet. Go watch it.

---

## Notes

- All input is lowercased automatically.
- Words not in the 400k vocabulary get a polite error, not a crash.
- PCA is fitted fresh for each plot, so axis labels include explained variance — PC1 (38.2%), etc.
- The model file lives in gensim's cache directory after the first download (`~/gensim-data/`). To free up space, just delete that folder — gensim will re-download on next use.

## Swapping models

Changing `MODEL_NAME` at the top of `explorer.py` is all it takes. Any gensim-compatible model works. To see what's available:

```python
import gensim.downloader as api
print(list(api.info()['models'].keys()))
```

Some options worth knowing about:

| Model | Size | Dims | Notes |
|---|---|---|---|
| `glove-wiki-gigaword-50` | 66 MB | 50 | default — fast, lightweight |
| `glove-wiki-gigaword-100` | 128 MB | 100 | more nuance, same vocab |
| `glove-wiki-gigaword-300` | 376 MB | 300 | diminishing returns for visualization |
| `word2vec-google-news-300` | 1.6 GB | 300 | different corpus, stronger on proper nouns |
| `fasttext-wiki-news-subwords-300` | 958 MB | 300 | handles unknown words via character n-grams |

PCA handles the dimensionality difference automatically. The fasttext model is the odd one out — it can embed words outside its vocabulary, so `_check()` would need updating if you switch to it.
