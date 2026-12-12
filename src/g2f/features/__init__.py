"""Feature engineering (Member B). Each module adds one feature group with a prefix:
wx_ weather, soil_, mgmt_, ec_, geno_pc_, hist_ (site history from earlier years only).

Rule: a function takes a DataFrame and returns it with new columns; it never reads 2023+ targets
when building features for earlier years.
"""
