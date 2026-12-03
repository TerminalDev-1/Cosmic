def rle_encode(s: str) -> str:
    if not s:
        return ''
    parts: list[str] = []
    cur, count = s[0], 1
    for ch in s[1:]:
        if ch == cur:
            count += 1
        else:
            parts.append(f'{cur}{count}')
            cur, count = ch, 1
    parts.append(f'{cur}{count}')
    return ''.join(parts)
