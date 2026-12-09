"""Greedy drafts from suffixes seen in the current conversation."""


def draft_suffix(tokens, limit, stop_id):
    if len(tokens) < 4 or limit < 1:
        return []
    for overlap in range(min(4, len(tokens) // 2), 1, -1):
        suffix = tokens[-overlap:]
        for end in range(len(tokens) - overlap, overlap - 1, -1):
            if tokens[end - overlap:end] == suffix:
                draft = tokens[end:min(end + limit, len(tokens) - overlap)]
                if stop_id in draft:
                    draft = draft[:draft.index(stop_id)]
                if draft:
                    return draft
    return []
