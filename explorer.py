#!/usr/bin/env python3
"""
Semantic Word Vector Explorer
Visualize GloVe word embeddings in 3D — search neighborhoods, run analogies,
and inspect the directions that encode meaning.

Usage:
    python explorer.py                          # interactive REPL
    python explorer.py explore ocean            # neighborhood plot
    python explorer.py analogy king man woman   # king − man + woman = ?
    python explorer.py diff man woman           # direction between two words
"""

import sys
import numpy as np
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import gensim.downloader as api


MODEL_NAME = "glove-wiki-gigaword-50"

HELP = """
Commands:
  explore <word> [n]              3D neighborhood (default n=30)
  analogy <pos1> <neg> <pos2>     pos1 − neg + pos2 = ?  (e.g. king man woman)
  diff <word1> <word2>            direction vector and what lies along it
  similar <word> [n]              print top-n similar words (default n=15)
  quit / exit
"""


class SemanticExplorer:
    def __init__(self, model_name=MODEL_NAME):
        print(f"Loading {model_name}  (downloads ~66 MB on first run)…")
        self.model = api.load(model_name)
        print(f"Ready — {len(self.model.key_to_index):,} words at {self.model.vector_size} dims\n")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check(self, *words):
        missing = [w for w in words if w not in self.model]
        if missing:
            print(f"Not in vocabulary: {missing}")
            return False
        return True

    def _pca3(self, words):
        """Reduce word vectors to 3D. Returns (coords ndarray, pca object)."""
        vecs = np.array([self.model[w] for w in words])
        n_components = min(3, len(words), vecs.shape[1])
        pca = PCA(n_components=n_components)
        coords = pca.fit_transform(vecs)
        # Pad to exactly 3 columns so callers can always index [:,0..2]
        if coords.shape[1] < 3:
            coords = np.hstack([coords, np.zeros((len(words), 3 - coords.shape[1]))])
        return coords, pca

    def _axis_labels(self, pca):
        evr = pca.explained_variance_ratio_
        return (
            f"PC1 ({evr[0]:.1%})",
            f"PC2 ({evr[1]:.1%})",
            f"PC3 ({evr[2]:.1%})" if len(evr) > 2 else "PC3",
        )

    def _line(self, fig, p1, p2, color, name):
        fig.add_trace(go.Scatter3d(
            x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
            mode="lines",
            line=dict(color=color, width=5),
            name=name,
        ))

    # ------------------------------------------------------------------
    # Public commands
    # ------------------------------------------------------------------

    def explore(self, word, topn=30):
        """Show a word and its nearest neighbors in an interactive 3D plot."""
        word = word.lower()
        if not self._check(word):
            return

        similar = self.model.most_similar(word, topn=topn)
        words = [word] + [w for w, _ in similar]
        scores = [1.0] + [s for _, s in similar]

        coords, pca = self._pca3(words)
        ax1, ax2, ax3 = self._axis_labels(pca)

        fig = go.Figure()

        # Neighbor cloud — coloured by similarity score
        fig.add_trace(go.Scatter3d(
            x=coords[1:, 0], y=coords[1:, 1], z=coords[1:, 2],
            mode="markers+text",
            text=words[1:],
            textposition="top center",
            textfont=dict(size=10),
            marker=dict(
                size=7,
                color=scores[1:],
                colorscale="Blues",
                cmin=min(scores[1:]),
                cmax=1.0,
                colorbar=dict(title="Similarity", thickness=12),
                showscale=True,
            ),
            name="Neighbors",
            hovertext=[f"{w}  sim={s:.3f}" for w, s in zip(words[1:], scores[1:])],
            hoverinfo="text",
        ))

        # Seed word
        fig.add_trace(go.Scatter3d(
            x=[coords[0, 0]], y=[coords[0, 1]], z=[coords[0, 2]],
            mode="markers+text",
            text=[word],
            textposition="top center",
            textfont=dict(size=14, color="crimson"),
            marker=dict(size=16, color="crimson", symbol="diamond"),
            name=f'"{word}"',
        ))

        fig.update_layout(
            title=f'Semantic neighborhood of "{word}"  (GloVe-50, {topn} neighbors)',
            scene=dict(xaxis_title=ax1, yaxis_title=ax2, zaxis_title=ax3),
        )
        fig.show()

    def analogy(self, pos1, neg, pos2, context_n=10):
        """
        Solve and visualize:  pos1 − neg + pos2 = ?
        e.g.  analogy("king", "man", "woman")  →  queen

        The two drawn arrows (neg→pos1 and pos2→result) should look parallel —
        that parallelism IS the "meaning direction" 3Blue1Brown was showing.
        """
        pos1, neg, pos2 = pos1.lower(), neg.lower(), pos2.lower()
        if not self._check(pos1, neg, pos2):
            return

        results = self.model.most_similar(positive=[pos1, pos2], negative=[neg], topn=5)
        result = results[0][0]

        print(f"  {pos1} − {neg} + {pos2}  ≈  {result}")
        print(f"  Top 5: {[w for w, _ in results]}\n")

        # Build a context cloud: nearest neighbours of each key word
        key_words = [pos1, neg, pos2, result]
        context: set[str] = set()
        for w in key_words:
            for neighbor, _ in self.model.most_similar(w, topn=context_n):
                context.add(neighbor)
        context -= set(key_words)
        context_words = list(context)

        all_words = key_words + context_words
        coords, pca = self._pca3(all_words)
        ax1, ax2, ax3 = self._axis_labels(pca)

        kc = coords[: len(key_words)]   # key word coords
        cc = coords[len(key_words) :]   # context coords
        ki = {w: i for i, w in enumerate(key_words)}

        palette = {pos1: "royalblue", neg: "darkorange", pos2: "seagreen", result: "crimson"}

        fig = go.Figure()

        # Context cloud
        fig.add_trace(go.Scatter3d(
            x=cc[:, 0], y=cc[:, 1], z=cc[:, 2],
            mode="markers+text",
            text=context_words,
            textposition="top center",
            textfont=dict(size=8, color="gray"),
            marker=dict(size=4, color="lightgray", opacity=0.45),
            name="Context",
        ))

        # Key words
        for word in key_words:
            i = ki[word]
            is_result = word == result
            fig.add_trace(go.Scatter3d(
                x=[kc[i, 0]], y=[kc[i, 1]], z=[kc[i, 2]],
                mode="markers+text",
                text=[word],
                textposition="top center",
                textfont=dict(size=13, color=palette[word]),
                marker=dict(
                    size=18 if is_result else 13,
                    color=palette[word],
                    symbol="diamond" if is_result else "circle",
                ),
                name=word,
            ))

        # The two analogy arrows — should look parallel in the 3D space
        self._line(fig, kc[ki[neg]], kc[ki[pos1]], "rgba(65,105,225,0.65)", f"{neg} → {pos1}")
        self._line(fig, kc[ki[pos2]], kc[ki[result]], "rgba(46,139,87,0.65)", f"{pos2} → {result}")

        fig.update_layout(
            title=f"Analogy:  {pos1} − {neg} + {pos2}  =  {result}",
            scene=dict(xaxis_title=ax1, yaxis_title=ax2, zaxis_title=ax3),
            annotations=[dict(
                text=(f"Blue arrow:  {neg} → {pos1}<br>"
                      f"Green arrow: {pos2} → {result}<br>"
                      "Parallel arrows = same direction = same relationship"),
                xref="paper", yref="paper", x=0.01, y=0.01,
                showarrow=False, align="left",
                bgcolor="rgba(255,255,255,0.8)", bordercolor="gray", borderwidth=1,
            )],
        )
        fig.show()
        return result

    def diff(self, word1, word2, topn=15):
        """
        Show the direction word2 → word1 and the words most aligned with it.
        Useful for exploring axes like 'gender', 'royalty', 'tense', etc.
        """
        word1, word2 = word1.lower(), word2.lower()
        if not self._check(word1, word2):
            return

        direction = self.model[word1] - self.model[word2]
        direction /= np.linalg.norm(direction)

        # Score every vocabulary word by projection onto this direction
        scores = {w: float(np.dot(self.model[w], direction)) for w in self.model.key_to_index}
        top_pos = sorted(scores, key=lambda w: -scores[w])[:topn]
        top_neg = sorted(scores, key=lambda w: scores[w])[:topn]

        print(f"\n  Direction: {word2} → {word1}")
        print(f"  + pole: {top_pos}")
        print(f"  − pole: {top_neg}\n")

        anchor_words = [word1, word2]
        context_words = [w for w in dict.fromkeys(top_pos + top_neg) if w not in anchor_words]
        all_words = anchor_words + context_words

        coords, pca = self._pca3(all_words)
        ax1, ax2, ax3 = self._axis_labels(pca)

        fig = go.Figure()

        # Words along the axis — colour by their projection score
        ctx_scores = [scores[w] for w in context_words]
        fig.add_trace(go.Scatter3d(
            x=coords[2:, 0], y=coords[2:, 1], z=coords[2:, 2],
            mode="markers+text",
            text=context_words,
            textposition="top center",
            textfont=dict(size=9),
            marker=dict(
                size=7,
                color=ctx_scores,
                colorscale="RdBu",
                colorbar=dict(title="Projection", thickness=12),
                showscale=True,
            ),
            name="Words along axis",
            hovertext=[f"{w}  proj={scores[w]:.3f}" for w in context_words],
            hoverinfo="text",
        ))

        # Anchor words
        for i, (w, color) in enumerate([(word1, "crimson"), (word2, "darkorange")]):
            fig.add_trace(go.Scatter3d(
                x=[coords[i, 0]], y=[coords[i, 1]], z=[coords[i, 2]],
                mode="markers+text",
                text=[w],
                textposition="top center",
                textfont=dict(size=14, color=color),
                marker=dict(size=16, color=color, symbol="diamond"),
                name=w,
            ))

        # Direction arrow
        self._line(fig, coords[1], coords[0], "rgba(200,50,50,0.7)", f"{word2} → {word1}")

        fig.update_layout(
            title=f"Direction:  {word2} → {word1}",
            scene=dict(xaxis_title=ax1, yaxis_title=ax2, zaxis_title=ax3),
        )
        fig.show()

    def similar(self, word, topn=15):
        word = word.lower()
        if not self._check(word):
            return
        for w, s in self.model.most_similar(word, topn=topn):
            print(f"  {w:<22} {s:.4f}")

    # ------------------------------------------------------------------
    # Interactive REPL
    # ------------------------------------------------------------------

    def interactive(self):
        print("=== Semantic Explorer  (GloVe-50) ===")
        print(HELP)
        while True:
            try:
                line = input(">> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not line:
                continue

            parts = line.lower().split()
            cmd, args = parts[0], parts[1:]

            if cmd in ("quit", "exit", "q"):
                print("Bye!")
                break
            elif cmd == "explore":
                if args:
                    self.explore(args[0], topn=int(args[1]) if len(args) > 1 else 30)
                else:
                    print("Usage: explore <word> [n]")
            elif cmd == "analogy":
                if len(args) == 3:
                    self.analogy(*args)
                else:
                    print("Usage: analogy <pos1> <neg> <pos2>")
            elif cmd == "diff":
                if len(args) == 2:
                    self.diff(*args)
                else:
                    print("Usage: diff <word1> <word2>")
            elif cmd == "similar":
                if args:
                    self.similar(args[0], topn=int(args[1]) if len(args) > 1 else 15)
                else:
                    print("Usage: similar <word> [n]")
            elif cmd == "help":
                print(HELP)
            else:
                print(f"Unknown command '{cmd}'. Type 'help' for a list.")


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    explorer = SemanticExplorer()

    if len(sys.argv) < 2:
        explorer.interactive()
    else:
        cmd = sys.argv[1]
        args = sys.argv[2:]
        if cmd == "explore":
            explorer.explore(args[0] if args else "ocean")
        elif cmd == "analogy" and len(args) == 3:
            explorer.analogy(*args)
        elif cmd == "diff" and len(args) == 2:
            explorer.diff(*args)
        elif cmd == "similar":
            explorer.similar(args[0] if args else "ocean")
        else:
            print(__doc__)
