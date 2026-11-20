# Reference-relative decision revision

PARE distinguishes two questions: what relational evidence suggests changing,
and how far that evidence should move an existing decision. Figure 1 follows
the computation from the recorded utterance to the revised score.

## Two complete task estimates

The reference `a` uses additive native-feature RBF kernels and a support-vector
readout. The proposal `n` combines a relational readout with an audiovisual
temporal readout. Direct pooled text, audio and video states accompany the
QR-projected pair relations. In the temporal branch, PLIF residual updates
precede pooling; the text state joins the pooled AV states at the readout.
The two raw readouts are averaged before bounding the proposal.

Both functions are fitted to task labels independently. The proposal learns
a complete estimate, not a residual target.

## Corrective direction and regulated extent

Let `d = n - a`, `e = y - a`, `C = E[e*d]` and `V = E[d*d]`.
At influence `lambda`, the reference-relative MSE improvement is

```text
R(a) - R(a + lambda*d) = 2*lambda*C - lambda^2*V.
```

Thus, direction and displacement have different roles. A proposal can have
higher standalone MSE yet improve the reference when `2*C < V < 2*C/lambda`
and `C > 0`. The mechanism analyses evaluate these quantities on the saved
predictions.

Reference fidelity defines the quadratic proximal objective
`0.5*||p-n||^2 + tau/2*||p-a||^2`. Its unique minimizer is
`s = a + (n-a)/(1+tau)`. The evaluated setting is `tau=3`, fixed after validation.
Panel (b) shows the equivalent subtraction, contraction and addition; panel (c)
shows the preserved direction and quarter displacement in prediction-function
space.

## Exact decision envelope

Because `a,n` are bounded to `[-1,1]`, the final score lies in
`[0.75*a-0.25, 0.75*a+0.25]`. A sign reversal is possible only for
`|a| <= 1/3`. Panel (d) plots this exact band, not an empirical fit.
Retention applies to the reference sign, whether that decision is right or wrong.

## Figure sources

- [Preview](figures/Fig1_PARE_v31.png)
- [Vector PDF](figures/Fig1_PARE_v31.pdf)
- [Editable draw.io](figures/Fig1_PARE_v31.drawio)
- [SVG artwork](figures/Fig1_PARE_v31.svg)

Text, audio waveform and video frames in panel (a) belong to the same recorded
MUStARD++ target. Feature tiles, event traces and panel (c) are schematic.
Third-party video stills retain their original rights; their inclusion in this
private working repository does not grant republication permission. OpenAI
Codex assisted with figure code and layout.
