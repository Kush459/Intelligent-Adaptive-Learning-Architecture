# Bayesian update and binomial quiz evidence

For quiz accuracy `a`, IALA uses `P(E|mastery)=0.20+0.75a` and `P(E|not mastery)=0.80-0.65a`, clamped to [.01,.99]. Posterior is `(likelihood × prior) / evidence`. Binomial values report exact and at-least score probabilities and expected correct `np`; the actual scored evidence drives the Bayes update.
