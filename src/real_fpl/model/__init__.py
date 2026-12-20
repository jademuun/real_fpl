"""Phase 3: baselines and models that predict FPL points per match.

The ladder (each must beat the one below on the validation season):
    baseline_season  his season-to-date points per match
    baseline_last4   his points per match over his last 4 matches
    trees_v1         gradient-boosted trees on model_rows FEATURES
    trees_v1_avail   trees_v1 x FPL's injury flag (availability.py): a rule, not learned
    trees_v3, two_part_v3 (+ _avail)  v2's DC split plus minutes_last (task 003b): stored for
                     the UI and the transfer advice read v3 since task 003c (v1 is still written, to switch back).
                     v2 is no longer written.
FPL's own xP is scored alongside for comparison (next match only), but never
written as a prediction: it doesn't exist for the current season.
"""
