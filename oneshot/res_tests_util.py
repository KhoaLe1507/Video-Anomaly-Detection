def flat(d, p=""):
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    return {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v}).items()}
