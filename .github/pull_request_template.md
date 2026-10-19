## Change

Describe the concrete behavior and why it is needed.

## Validation

List commands run and their results.

## Determinism

- [ ] Time, power, energy, and GPU-time use the agreed integer units.
- [ ] Decisions use explicit stable tie-breaks; no unordered iteration or Python hash seeding.
- [ ] Policies cannot access true service or future completion events.
- [ ] Mutable policy/RNG data is explicit snapshot state.
- [ ] No global RNG; every draw goes through a keyed `fairdr.rng` stream before time zero.
- [ ] Replay, fork isolation, and zero-event behavior were checked where affected.
- [ ] Notebook outputs and raw/results data are excluded.
