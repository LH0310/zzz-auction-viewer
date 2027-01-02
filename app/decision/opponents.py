"""Room-local response and next-observed-increment model.

A conditional reply to us and a continuation among rivals when we stand
aside are different questions. Share slopes, estimate a leader effect and
a price interaction. No simulated settlement or future receipt as a feature.
"""

import numpy as np
from functools import lru_cache
from game_rules import WEALTHY, PUBLIC, NEWCOMER_RULES, recorded_venue


def logistic(x):
    y = np.exp(-np.abs(x))
    return np.where(x < 0, y / (1 + y), 1 / (1 + y))


def observations(series, rules=PUBLIC):
    for key, quotes in sorted(series.items()):
        seen = set()
        for b in quotes:
            if not isinstance(b, dict):
                continue
            price = b.get("price")
            if (
                type(price) != int
                or price < rules.start
                or not rules.legal_price(price)
                or price in seen
                or b.get("stage") not in (2, 3, 4)
                or type(b.get("own")) != bool
                or type(b.get("reply")) != bool
            ):
                continue
            seen.add(price)
            yield key, b


class Ledger:
    def __init__(self, rules=PUBLIC):
        self.rules = rules
        self.games = {}
        self.gross = {}
        self.rush_rows = {}

    def learn(self, g):
        if recorded_venue(g) != self.rules.name:
            return
        if g.get("end") not in ("settle", "round_reset"):
            return
        if self.rules == WEALTHY:
            from .rush_signal import record
            sample = record(g)
            if sample:
                self.rush_rows.setdefault(g["id"],sample)
        if g.get("bidHistory") and isinstance(g["bidHistory"], list):
            self.games.setdefault(g["id"], g["bidHistory"])
            if self.rules == WEALTHY:
                from game_rules import current_match
                from market_log import closing
                receipt = closing(g) if current_match(g) else None
                if receipt:
                    self.gross.setdefault(g["id"], receipt["value"])

    def before(self, key, seed=None):
        data = {i: events for i, events in self.games.items() if i[:15] < key[:15]}
        rows = list(observations(data, self.rules))
        if self.rules == WEALTHY:
            from .venue_market import WealthyMarket
            import os
            from .auction_edge import fit
            market = WealthyMarket(rows)
            mode=os.environ.get("AUCTION_RUSH_SIGNAL","shadow")
            if mode in ("shadow","on"):
                from .rush_signal import train
                past = [v for k,v in sorted(self.rush_rows.items()) if k[:15]<key[:15]]
                if past:
                    market.rush_model = (train(past),len(past))
                    market.rush_mode = mode
            if os.environ.get("AUCTION_BID_EDGE","on") == "on":
                from wealthy_prior import edge
                market.auction_edge = edge(seed, rows, self.gross) if seed is not None else fit(rows, self.gross)
            return market
        if self.rules == NEWCOMER_RULES:
            from .venue_market import NewcomerMarket
            return NewcomerMarket(rows)
        if {b["reply"] for _, b in rows if b["own"]} != {True, False}:
            return None
        if {b["reply"] for _, b in rows if not b["own"]} != {True, False}:
            return None
        return Model(rows)


class Model:
    def __init__(self, rows, rules=PUBLIC):
        self.rules = rules
        self.rows = rows
        self.games = len(set(i for i, x in rows))
        self.own = [b for i, b in rows if b["own"]]
        self.own_games = len(set(i for i, b in rows if b["own"]))
        self.closes = [x["price"] for i, x in rows if not x["reply"]]
        self.maxprice = max(x["price"] for i, x in rows)
        for i, x in rows:
            nxt = x.get("next")
            if type(nxt) is int and self.rules.legal_price(nxt):
                self.maxprice = max(self.maxprice, nxt)
        price = np.array([x["price"] for i, x in rows])
        stage = np.array([x["stage"] for i, x in rows])
        own = np.array([x["own"] for i, x in rows])
        mean = np.array(
            [
                x["mean"]
                if type(x.get("mean")) in (float, int) and 0 < x["mean"] < 40000000
                else np.nan
                for i, x in rows
            ]
        )
        self.center = float(price.mean())
        self.unit = max(self.rules.increment, float(price.std()))
        self.board = float(np.nanmedian(mean)) if np.isfinite(mean).any() else self.center
        mean = np.where(np.isfinite(mean), mean, self.board)
        self.jump = {}
        self.jump_round = {}
        self.mix_terms = np.zeros((2, 5, 2))
        for who in (True, False):
            pairs = [
                (b["price"], int(b["next"] - b["price"]), b["stage"], key)
                for key, b in rows
                if b["own"] == who
                and b.get("linked")
                and b["reply"]
                and type(b.get("next")) == int
                and b["price"] < b["next"]
                and self.rules.legal_price(b["next"])
            ]
            events = np.asarray([x[:3] for x in pairs], dtype=float).reshape(-1, 3)
            self.jump[who] = events[:, :2]
            self.jump_round[who] = events[:, 2]
            self._fit_jump_mix(who, events, np.asarray([x[3] for x in pairs]))
        self.round_mix = np.clip(
            self.mix_terms[:, :, 0] / np.maximum(self.mix_terms[:, :, 1], 1.0e-12), 0.0, 1.0
        )
        # Gaussian regularization in units of one observed price SD. No
        # fixed high-price decay or clipping to the legacy reply curve.
        X = self.design(price, stage, mean, own)
        y = np.array([b["reply"] for i, b in rows], float)
        precision = np.eye(X.shape[1])
        precision[0, 0] = 0.25
        coef = np.zeros(X.shape[1])
        for _ in range(30):
            p = logistic(X @ coef)
            H = (X.T * (p * (1 - p))) @ X + precision
            delta = np.linalg.solve(H, X.T @ (y - p) - precision @ coef)
            coef += delta
            if abs(delta).max() < 1.0e-8:
                break
        self.coef = coef
        self.cov = np.linalg.inv(H)
        self.at = {}
        for x in self.own:
            key = x["price"]
            a, n = self.at.get(key, (0, 0))
            self.at[key] = a + int(x["reply"]), n + 1

    def _fit_jump_mix(self, own, events, games):
        # How much does conditioning jumps on round help? Fit a convex
        # mixture against other matches. Exclude every bid of the test game
        # together; its final price or its other jumps must not be predictors.
        if not len(events):
            return
        prices, jumps, rounds = events.T
        bw = max(self.rules.increment, 1.06 * float(prices.std()) * len(prices) ** (-0.2))
        points = np.unique(jumps)
        if len(points) < 2:
            return
        widths = np.diff(points) / self.rules.increment
        for i, (price, step, rd) in enumerate(events):
            w = np.exp(-0.5 * ((prices - price) / bw) ** 2) * (games != games[i])
            same = w * (rounds == rd)
            if not same.sum():
                continue

            def cdf(mass):
                counts = np.bincount(
                    np.searchsorted(points, jumps), weights=mass, minlength=len(points)
                )
                return counts.cumsum()[:-1] / mass.sum()

            base = cdf(w)
            diff = (cdf(same) - base) * same.sum() / (same.sum() + np.sqrt(len(events)))
            residual = (points[:-1] >= step) - base
            self.mix_terms[int(own), int(rd)] += [
                float((diff * widths) @ residual),
                float((diff * widths) @ diff),
            ]

    def design(self, price, stage, mean, own):
        x = (np.asarray(price) - self.center) / self.unit
        who = np.asarray(own, dtype=float) - 0.5
        return np.stack(
            np.broadcast_arrays(
                1.0,
                x,
                np.asarray(stage) - 3.0,
                (np.asarray(mean) - self.board) / self.unit,
                who,
                who * x,
            ),
            axis=-1,
        )

    def probability(self, price, stage, mean, own=True):
        return logistic(self.design(price, stage, mean, own) @ self.coef)

    def summary(self):
        return dict(
            games=self.games,
            ownGames=self.own_games,
            observations=len(self.rows),
            own=len(self.own),
            yes=sum(x["reply"] for x in self.own),
            steps=len(self.jump[True]),
            single=int(np.sum(self.jump[True][:, 1] == self.rules.increment)),
        )

    @lru_cache(maxsize=8)
    def transitions(self, size, own, stage=None):
        """Conditional next visible price. Smooth over nearby observed prices.
        Rows beyond support terminate. A missed frame can hide multiple bids.
        """
        prices = np.r_[0, self.rules.start + self.rules.increment * np.arange(size - 1)]
        out = np.zeros((size, size))
        out[0, 1] = 1
        pairs = self.jump[own]
        # Early finales are triggered by a player. Keep the pooled kernel
        # there until a round-specific fit beats it in walk-forward tests.
        if stage is not None and stage != 4:
            return self.transitions(size, own)
        if stage is not None:
            # Pool the same venue and leader type when there are few
            # observed jumps at this exact round. As data grows the local
            # distribution dominates. No event is discarded as an outlier.
            same = pairs[self.jump_round[own] == stage]
            pooled = self.transitions(size, own)
            if not len(same):
                return pooled
            # A small set of remote price points cannot determine the
            # distribution near this tick. Shrink by *local* observation mass.
            bandwidth = max(self.rules.increment, 1.06 * float(pairs[:, 0].std()) * len(pairs) ** (-0.2))
            local = np.exp(-0.5 * ((prices[:, None] - same[:, 0]) / bandwidth) ** 2).sum(
                1, keepdims=True
            )
            weight = self.round_mix[int(own), stage] * local / (local + np.sqrt(len(pairs)))
            pairs = same
        if len(pairs):
            p, d = pairs.T
            bw = bandwidth if stage is not None else max(self.rules.increment, 1.06 * float(p.std()) * len(p) ** (-0.2))
            logw = -0.5 * ((prices[1:, None] - p) / bw) ** 2
            logw -= logw.max(axis=1, keepdims=True)
            weights = np.exp(logw)
            for shift in np.unique(d):
                jump = int(shift // self.rules.increment)
                if jump >= size - 1:
                    continue
                ix = np.arange(1, size - jump)
                out[ix, ix + jump] = weights[: len(ix), d == shift].sum(1)
        totals = out.sum(1)
        ix = np.where(totals[:-1] == 0)[0]
        out[ix, ix + 1] = 1
        out = out / np.maximum(out.sum(1, keepdims=True), 1e-300)
        if stage is not None:
            return weight * out + (1 - weight) * pooled
        return out

    def curves(self, prices, stage, mean, shock=0.0):
        ans = []
        for who in (True, False):
            X = self.design(prices, stage, mean, who)
            sd = np.sqrt(((X @ self.cov) * X).sum(1)) if shock else 0.0
            q = logistic(X @ self.coef + shock * sd)
            q[0] = 1.0
            q[-1] = 0.0
            ans.append((q, self.transitions(len(prices), who, stage)))
        return ans

    def detail(self, price, stage, mean):
        yes, n = self.at.get(price, (0, 0))
        return dict(
            self.summary(),
            exact=n,
            exactYes=yes,
            source="public_history",
            extrapolated=price > max(self.at),
            roundJumps=[int((self.jump_round[q] == stage).sum()) for q in (True, False)],
        )
