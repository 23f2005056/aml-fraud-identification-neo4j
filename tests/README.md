Add tests as features are implemented. First required tests:

- Account key remains unique across banks.
- Re-importing a transaction does not duplicate graph nodes or relationships.
- Feature generation at timestamp t excludes transactions at or after t.
- The laundering label is never included in model features.
- Investigation narrative evidence IDs must exist in the supplied evidence bundle.
